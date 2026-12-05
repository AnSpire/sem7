import httpx
import numpy as np
import pytest
import yaml

from mentor.adapters import ollama
from mentor.api import app
from mentor.config import load_settings
from mentor.domain import Chunk
from mentor.prompts import REFUSAL_TEXT
from mentor.runtime import make_store


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_routes_follow_selected_knowledge_base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for config_name, kb_id, doc_id in (
        ("config.yaml", "pilot", "P1"),
        ("config.progit.yaml", "progit-v1", "G1"),
    ):
        folder = tmp_path / kb_id
        folder.mkdir()
        pdf = folder / "course.pdf"
        pdf.write_bytes(b"%PDF-1.7\n" + doc_id.encode())
        config_path = tmp_path / config_name
        config_path.write_text(
            yaml.safe_dump(
                {
                    "knowledge_base": {
                        "kb_id": kb_id,
                        "documents": [
                            {"doc_id": doc_id, "title": doc_id, "path": str(pdf), "chapter": 1}
                        ],
                    },
                    "paths": {"index_dir": str(folder / "index")},
                }
            ),
            encoding="utf-8",
        )
        store = make_store(load_settings(config_path))
        chunk = Chunk(
            chunk_id=f"{doc_id}-1",
            doc_id=doc_id,
            doc_title=doc_id,
            section=None,
            section_title=None,
            page_from=1,
            page_to=1,
            text=f"Material for {doc_id}",
            text_for_embedding=doc_id,
        )
        store.add([chunk], np.array([[1.0, 0.0]], dtype=np.float32))
        store.save()

    calls = []

    def handle_ollama(request):
        calls.append(request.url.path)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
        if request.url.path == "/api/chat":
            assert b"Material for G1" in request.content
            content = REFUSAL_TEXT if b"out of scope" in request.content else "Answer [1]"
            return httpx.Response(200, json={"message": {"content": content}})
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200, json={"models": [{"name": "bge-m3:latest"}, {"name": "qwen3:8b"}]}
        )

    def ollama_client(base_url, timeout_s):
        return httpx.Client(
            base_url=base_url, timeout=timeout_s, transport=httpx.MockTransport(handle_ollama)
        )

    monkeypatch.setattr(ollama, "_client", ollama_client)
    base = "/api/v1/knowledge-base"
    pdfs = f"{base}/documents"
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        assert (await client.get("/health/ready")).json() == {"status": "ready", "kb_id": "pilot"}
        assert (await client.post(base, json={"id": "progit-v1"})).status_code == 200
        assert (await client.get("/health/ready")).json()["kb_id"] == "progit-v1"

        response = await client.post("/api/v1/search", json={"query": "topic", "top_k": 1})
        assert [hit["doc_id"] for hit in response.json()] == ["G1"]
        assert "/api/chat" not in calls
        assert (
            await client.post("/api/v1/search", json={"query": "x", "top_k": 0})
        ).status_code == 422

        response = await client.post("/api/v1/answers", json={"question": "topic"})
        assert response.json()["citations"][0]["doc_id"] == "G1"
        response = await client.post("/api/v1/answers", json={"question": "out of scope"})
        assert response.status_code == 200 and response.json()["refused"] is True
        assert (await client.post("/api/v1/answers", json={"question": " "})).status_code == 422

        response = await client.get(f"{pdfs}/G1/pdf", headers={"Range": "bytes=0-3"})
        assert response.status_code == 206 and response.content == b"%PDF"
        assert response.headers["content-type"] == "application/pdf"
        assert (await client.get(f"{pdfs}/P1/pdf")).status_code == 404

        (tmp_path / "progit-v1" / "index" / "manifest.json").unlink()
        assert (await client.get("/health/ready")).status_code == 503
        assert (await client.post("/api/v1/search", json={"query": "topic"})).status_code == 503
