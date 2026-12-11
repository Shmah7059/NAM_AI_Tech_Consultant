from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openapi_core import OpenAPI
from openapi_core.testing import MockRequest, MockResponse

from app.config import get_settings
from app.main import create_app
from app.memory.embeddings import FastEmbedProvider
from app.memory.index import MemoryIndex, MemoryIndexer, SearchFilterSpec
from app.memory.rerank import OptionalReranker, RerankOutput
from app.memory.vision import VisionCaptioner
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard
from tests.fixtures.kb_sample.pack import populate_fixture_crawl_db

REPO_ROOT = Path(__file__).resolve().parents[2]
OPENAPI_PATH = REPO_ROOT / "contracts" / "task1.openapi.yaml"


async def test_fixture_indexing_search_filters_removed_exclusion_and_api_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    kb_db_path = data_dir / "kb.sqlite"
    llm_db_path = data_dir / "llm_calls.sqlite"
    images_dir = data_dir / "images"

    _, vision_client = await populate_fixture_crawl_db(db_path=kb_db_path, images_dir=images_dir)
    pricing = load_pricing(REPO_ROOT / "pricing.json")
    logger = LLMCallLogger(llm_db_path)
    guard = SpendGuard(logger=logger, max_spend_inr=100.0)
    registry = PromptRegistry(REPO_ROOT / "prompts")

    captioner = VisionCaptioner(
        kb_db_path=kb_db_path,
        client=vision_client,
        pricing=pricing,
        usd_inr=85.0,
        llm_logger=logger,
        spend_guard=guard,
        prompt_registry=registry,
        model="claude-haiku-5-5",
    )
    embedder = FastEmbedProvider(model_name="BAAI/bge-small-en-v1.5")
    indexer = MemoryIndexer(db_path=kb_db_path, embedder=embedder, captioner=captioner)

    summary = await indexer.index_all(run_id="test-fixture-index", include_captions=True)
    assert summary.articles_indexed == 14
    assert summary.image_chunks == 10
    assert summary.images_skipped_decorative == 1
    assert summary.caption_cost_inr > 0
    assert summary.cost_per_100_images_inr > 0

    # Re-indexing unchanged fixture DB hits vision cache 100% (0 new LLM caption calls).
    prev_calls = vision_client.calls_count
    second_summary = await indexer.index_all(run_id="test-fixture-reindex", include_captions=True)
    assert vision_client.calls_count == prev_calls
    assert second_summary.images_captioned_new == 0
    assert second_summary.images_cache_hits == 11

    # Verify POST /v1/search HTTP endpoint + OpenAPI contract + filters.
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("TASK1_API_KEY", "test-search-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    get_settings.cache_clear()

    app = create_app()
    app.state.embedder = embedder
    spec = OpenAPI.from_file_path(str(OPENAPI_PATH))

    with TestClient(app) as client:
        req_body = {"query": "Connect Live Domain Mailboxes quota", "top_k": 5}
        headers = {"X-API-Key": "test-search-key", "X-Request-ID": "req-search-1"}
        resp = client.post("/v1/search", headers=headers, json=req_body)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["total"] >= 1
        assert data["passages"][0]["article_id"] == "5000558363"

        # Validate HTTP exchange directly against contracts/task1.openapi.yaml.
        oapi_req = MockRequest(
            host_url="http://localhost:8001",
            method="post",
            path="/v1/search",
            headers=headers,
            data=json.dumps(req_body).encode("utf-8"),
        )
        spec.validate_request(oapi_req)
        spec.validate_response(
            oapi_req,
            MockResponse(data=resp.content, status_code=200, headers=dict(resp.headers)),
        )

        # Test type="image" filter returns only image chunks.
        img_resp = client.post(
            "/v1/search",
            headers=headers,
            json={
                "query": "Force HTTPS Redirect button",
                "top_k": 5,
                "filters": {"type": "image", "category": "Domains & DNS"},
            },
        )
        assert img_resp.status_code == 200
        img_passages = img_resp.json()["passages"]
        assert len(img_passages) >= 1
        assert all(p["chunk_type"] == "image" for p in img_passages)
        assert all(p["category"] == "Domains & DNS" for p in img_passages)
        assert img_passages[0]["article_id"] == "5000665570"

        # Test 401 unauthorized + 422 validation error.
        unauth = client.post("/v1/search", headers={"X-API-Key": "wrong"}, json=req_body)
        assert unauth.status_code == 401
        assert unauth.json()["error"]["code"] == "unauthorized"

        bad = client.post("/v1/search", headers=headers, json={"query": ""})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "validation_error"

        # Removed articles (status != active) must NEVER be returned by dense, keyword, or hybrid!
        with closing(sqlite3.connect(kb_db_path)) as conn:
            conn.execute("UPDATE pages SET status = 'removed' WHERE article_id = '5000665570'")
            conn.commit()
        await indexer.index_all(run_id="test-remove-sync", include_captions=True)

        after_remove = client.post(
            "/v1/search",
            headers=headers,
            json={"query": "SSL Certificate Force HTTPS Redirect", "top_k": 10},
        )
        assert after_remove.status_code == 200
        returned_articles = {p["article_id"] for p in after_remove.json()["passages"]}
        assert "5000665570" not in returned_articles

    idx = MemoryIndex(kb_db_path)
    q_vec = await embedder.embed_query("SSL Certificate Force HTTPS Redirect")
    for mode in ("dense", "keyword", "hybrid"):
        mode_hits = await idx.search(
            query="SSL Certificate Force HTTPS Redirect",
            query_vector=q_vec,
            top_k=15,
            mode=mode,
            filters=SearchFilterSpec(category="Domains & DNS"),
        )
        assert all(h.article_id != "5000665570" for h in mode_hits)
    get_settings.cache_clear()


async def test_optional_reranker_off_by_default_and_reorders_when_enabled(tmp_path: Path) -> None:
    class FakeRerankClient:
        def __init__(self) -> None:
            self.called = False

        async def rerank(self, *, prompt_text: str, model: str) -> tuple[RerankOutput, int, int]:
            _ = (prompt_text, model)
            self.called = True
            return RerankOutput(ranked_chunk_ids=["c2", "c1"]), 120, 25

    pricing = load_pricing(REPO_ROOT / "pricing.json")
    logger = LLMCallLogger(tmp_path / "llm.sqlite")
    guard = SpendGuard(logger=logger, max_spend_inr=10.0)
    registry = PromptRegistry(REPO_ROOT / "prompts")
    fake_client = FakeRerankClient()

    from app.memory.index import SearchHit

    hits = [
        SearchHit(
            chunk_id="c1",
            article_id="a1",
            title="A1",
            url="https://example.invalid/1",
            category="Cat",
            folder="Fol",
            chunk_type="text",
            score=0.9,
            snippet="first",
            text="first",
        ),
        SearchHit(
            chunk_id="c2",
            article_id="a2",
            title="A2",
            url="https://example.invalid/2",
            category="Cat",
            folder="Fol",
            chunk_type="text",
            score=0.8,
            snippet="second",
            text="second",
        ),
    ]

    off_reranker = OptionalReranker(
        enabled=False,
        client=fake_client,
        pricing=pricing,
        usd_inr=85.0,
        llm_logger=logger,
        spend_guard=guard,
        prompt_registry=registry,
        model="claude-haiku-5-5",
    )
    out_off = await off_reranker.rerank_hits(query="q", hits=hits, top_k=2, run_id="r-off")
    assert fake_client.called is False
    assert [h.chunk_id for h in out_off] == ["c1", "c2"]

    on_reranker = OptionalReranker(
        enabled=True,
        client=fake_client,
        pricing=pricing,
        usd_inr=85.0,
        llm_logger=logger,
        spend_guard=guard,
        prompt_registry=registry,
        model="claude-haiku-5-5",
    )
    out_on = await on_reranker.rerank_hits(query="q", hits=hits, top_k=2, run_id="r-on")
    assert fake_client.called is True
    assert [h.chunk_id for h in out_on] == ["c2", "c1"]
