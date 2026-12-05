"""Сборка адаптеров и сервисов для CLI и HTTP API."""

from mentor.adapters.numpy_store import NumpyVectorStore
from mentor.adapters.ollama import OllamaEmbedder, OllamaLLM
from mentor.config import Settings
from mentor.services.answer import AnswerService
from mentor.services.ingest import build_manifest


def make_embedder(settings: Settings) -> OllamaEmbedder:
    o = settings.ollama
    return OllamaEmbedder(o.base_url, o.embed_model, o.embed_batch_size, o.timeout_s)


def make_llm(settings: Settings) -> OllamaLLM:
    o = settings.ollama
    return OllamaLLM(o.base_url, o.llm_model, o.num_ctx, o.temperature, o.think, o.timeout_s)


def make_store(settings: Settings) -> NumpyVectorStore:
    return NumpyVectorStore(settings.index_dir, build_manifest(settings))


def load_answer_service(settings: Settings) -> AnswerService:
    store = make_store(settings)
    store.load()
    return AnswerService(
        embedder=make_embedder(settings),
        store=store,
        llm=make_llm(settings),
        model_name=settings.ollama.llm_model,
        top_k=settings.retrieval.top_k,
        min_score=settings.retrieval.min_score,
    )
