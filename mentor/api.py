"""REST API наставника."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from os.path import commonpath
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from mentor.adapters.numpy_store import IndexMismatchError
from mentor.adapters.ollama import OllamaError, list_models, model_available
from mentor.config import Settings, ensure_allowed_documents, load_settings
from mentor.domain import Citation
from mentor.runtime import load_answer_service
from mentor.services.answer import AnswerService

KNOWLEDGE_BASE_PATH = "/api/v1/knowledge-base"
UNAVAILABLE = {503: {"description": "База, индекс или Ollama недоступны"}}
logger = logging.getLogger(__name__)

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class KnowledgeBase(BaseModel):
    id: str
    folder: str


class KnowledgeBaseSelection(BaseModel):
    id: NonEmptyText


class AnswerRequest(BaseModel):
    question: NonEmptyText


class AnswerResponse(BaseModel):
    answer_text: str
    refused: bool
    citations: list[Citation]


class SearchRequest(BaseModel):
    query: NonEmptyText
    top_k: Annotated[int, Field(gt=0)] | None = None


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str | None
    page_from: int
    page_to: int
    text: str
    score: float


class Readiness(BaseModel):
    status: Literal["ready"] = "ready"
    kb_id: str


@dataclass(frozen=True)
class CatalogEntry:
    info: KnowledgeBase
    settings: Settings


def load_catalog(config_dir: Path) -> dict[str, CatalogEntry]:
    catalog: dict[str, CatalogEntry] = {}
    config_paths = [config_dir / "config.yaml", *sorted(config_dir.glob("config.*.yaml"))]
    for path in config_paths:
        if not path.is_file():
            continue
        settings = load_settings(path)
        ensure_allowed_documents(settings)
        kb_id = settings.knowledge_base.kb_id
        if kb_id in catalog:
            raise ValueError(f"Повторяющийся kb_id {kb_id!r} в {path.name}")
        info = KnowledgeBase(id=kb_id, folder=materials_folder(settings))
        catalog[kb_id] = CatalogEntry(info, settings)
    return catalog


def materials_folder(settings: Settings) -> str:
    parents = [settings.resolve(doc.path).parent for doc in settings.knowledge_base.documents]
    if parents:
        try:
            return Path(commonpath(parents)).name or settings.root.name
        except ValueError:
            # На Windows документы могут находиться на разных дисках.
            pass
    return settings.root.name


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.knowledge_bases = load_catalog(Path.cwd())
    app.state.selected_knowledge_base_id = None
    yield


app = FastAPI(title="Mentor API", lifespan=lifespan)


def active_settings(request: Request) -> Settings:
    catalog: dict[str, CatalogEntry] = request.app.state.knowledge_bases
    kb_id = request.app.state.selected_knowledge_base_id
    entry = catalog[kb_id] if kb_id is not None else next(iter(catalog.values()), None)
    if entry is None:
        raise HTTPException(status_code=503, detail="Нет настроенных баз знаний")
    return entry.settings


ActiveSettings = Annotated[Settings, Depends(active_settings)]


def require_answer_service(settings: Settings) -> AnswerService:
    try:
        return load_answer_service(settings)
    except (IndexMismatchError, OSError, ValueError, EOFError) as exc:
        logger.warning("Индекс базы %s недоступен: %s", settings.knowledge_base.kb_id, exc)
        raise HTTPException(
            status_code=503, detail="Индекс базы недоступен. Выполните mentor ingest."
        ) from exc


@app.exception_handler(httpx.HTTPError)
@app.exception_handler(OllamaError)
async def ollama_unavailable(_request: Request, exc: Exception) -> JSONResponse:
    logger.warning("Ошибка Ollama: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "Ollama недоступна"})


@app.get(KNOWLEDGE_BASE_PATH)
async def list_knowledge_bases(request: Request) -> list[KnowledgeBase]:
    return [entry.info for entry in request.app.state.knowledge_bases.values()]


@app.post(KNOWLEDGE_BASE_PATH, responses={404: {"description": "База знаний не найдена"}})
async def select_knowledge_base(
    selection: KnowledgeBaseSelection, request: Request
) -> KnowledgeBase:
    entry = request.app.state.knowledge_bases.get(selection.id)
    if entry is None:
        raise HTTPException(status_code=404, detail="База знаний не найдена")
    request.app.state.selected_knowledge_base_id = entry.info.id
    return entry.info


@app.post("/api/v1/answers", responses=UNAVAILABLE)
def answer(payload: AnswerRequest, settings: ActiveSettings) -> AnswerResponse:
    result = require_answer_service(settings).ask(payload.question)
    return AnswerResponse.model_validate(result, from_attributes=True)


@app.post("/api/v1/search", responses=UNAVAILABLE)
def search(payload: SearchRequest, settings: ActiveSettings) -> list[SearchHit]:
    retrieved = require_answer_service(settings).retrieve(payload.query, payload.top_k)
    hits = []
    for hit in retrieved:
        chunk = hit.chunk
        hits.append(
            SearchHit(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                section=chunk.section,
                page_from=chunk.page_from,
                page_to=chunk.page_to,
                text=chunk.text,
                score=hit.score,
            )
        )
    return hits


@app.get(
    KNOWLEDGE_BASE_PATH + "/documents/{doc_id}/pdf",
    response_class=FileResponse,
    responses={
        200: {"content": {"application/pdf": {}}},
        404: {"description": "PDF не найден"},
        **UNAVAILABLE,
    },
)
def document_pdf(doc_id: str, settings: ActiveSettings) -> FileResponse:
    doc = next((doc for doc in settings.knowledge_base.documents if doc.doc_id == doc_id), None)
    if doc is None or not (path := settings.resolve(doc.path)).is_file():
        raise HTTPException(status_code=404, detail="PDF не найден в выбранной базе")
    return FileResponse(
        path, media_type="application/pdf", filename=path.name, content_disposition_type="inline"
    )


@app.get("/health/ready", responses=UNAVAILABLE)
def ready(settings: ActiveSettings) -> Readiness:
    require_answer_service(settings)
    ollama = settings.ollama
    available = list_models(ollama.base_url)
    missing = [
        name
        for name in (ollama.embed_model, ollama.llm_model)
        if not model_available(name, available)
    ]
    if missing:
        raise HTTPException(
            status_code=503, detail=f"Модели Ollama недоступны: {', '.join(missing)}"
        )
    return Readiness(kb_id=settings.knowledge_base.kb_id)
