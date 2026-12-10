from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import jsonschema
import pytest
from fastapi.testclient import TestClient
from openapi_core import OpenAPI
from openapi_core.testing import MockRequest, MockResponse
from PIL import Image

from app.answer.pipeline import FixtureAnswerClient
from app.config import get_settings
from app.main import create_app
from app.memory.embeddings import FastEmbedProvider
from app.memory.index import MemoryIndexer
from app.memory.vision import VisionCaptioner
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard
from tests.fixtures.kb_sample.pack import populate_fixture_crawl_db

REPO_ROOT = Path(__file__).resolve().parents[2]
OPENAPI_PATH = REPO_ROOT / "contracts" / "task1.openapi.yaml"
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"
API_KEY = "test-task1-full-key"


def _assert_openapi(
    spec: OpenAPI,
    client: TestClient,
    *,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    expected_status: int = 200,
    validate_req: bool = True,
) -> dict[str, Any]:
    req_headers = dict(headers or {})
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    resp = client.request(method, path, headers=req_headers, json=json_body)
    assert resp.status_code == expected_status, resp.text
    assert "x-request-id" in {k.lower() for k in resp.headers}

    split_url = urlsplit(path)
    openapi_req = MockRequest(
        host_url="http://localhost:8001",
        method=method.lower(),
        path=split_url.path,
        args=dict(parse_qsl(split_url.query)),
        headers=req_headers,
        data=raw_body,
    )
    if validate_req:
        spec.validate_request(openapi_req)

    openapi_resp = MockResponse(
        data=resp.content,
        status_code=resp.status_code,
        headers=dict(resp.headers),
    )
    spec.validate_response(openapi_req, openapi_resp)
    return dict(resp.json())


async def test_all_contract_endpoints_and_error_modes_on_real_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate every operation in contracts/task1.openapi.yaml against live FastAPI app."""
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
    await indexer.index_all(run_id="api-contract-seed", include_captions=True)

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("TASK1_API_KEY", API_KEY)
    monkeypatch.setenv("USE_FIXTURE_LLM", "true")
    monkeypatch.setenv("API_RATE_LIMIT_PER_MIN", "25")
    get_settings.cache_clear()

    spec = OpenAPI.from_file_path(str(OPENAPI_PATH))
    citation_validator = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS_DIR / "citation.schema.json").read_text(encoding="utf-8"))
    )
    usage_validator = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS_DIR / "usage.schema.json").read_text(encoding="utf-8"))
    )

    app = create_app()
    app.state.embedder = embedder
    app.state.answer_client = FixtureAnswerClient()
    app.state.vision_client = vision_client

    auth = {"X-API-Key": API_KEY, "X-Request-ID": "req-full-01"}

    try:
        with TestClient(app) as client:
            # 1) Health + OpenAPI /docs availability
            health = _assert_openapi(spec, client, method="GET", path="/v1/health")
            assert health["status"] == "ok"
            assert health["kb_snapshot_at"] is not None
            docs_resp = client.get("/docs")
            assert docs_resp.status_code == 200

            # 2) POST /v1/search (default hybrid)
            searched = _assert_openapi(
                spec,
                client,
                method="POST",
                path="/v1/search",
                headers=auth,
                json_body={"query": "Stripe signing secret whsec_", "top_k": 5},
                expected_status=200,
            )
            assert searched["total"] >= 1

            # 3) POST /v1/ask answered + screenshot thumbnail + usage/citation schemas
            asked = _assert_openapi(
                spec,
                client,
                method="POST",
                path="/v1/ask",
                headers=auth,
                json_body={
                    "question": (
                        "Which Stripe webhook event name and secret prefix appear in setup?"
                    )
                },
                expected_status=200,
            )
            assert asked["status"] in ("answered", "partial")
            assert asked["request_id"] == "req-full-01"
            for cit in asked["citations"]:
                citation_validator.validate(cit)
            usage_validator.validate(asked["usage"])
            assert len(asked["images"]) >= 1

            # 4) POST /v1/ask with optional uploaded base64 image
            buf = BytesIO()
            Image.new("RGB", (90, 60), (220, 230, 240)).save(buf, format="PNG")
            asked_img = _assert_openapi(
                spec,
                client,
                method="POST",
                path="/v1/ask",
                headers=auth,
                json_body={
                    "question": "How do I force HTTPS?",
                    "image": {
                        "media_type": "image/png",
                        "data_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                        "filename": "ssl.png",
                    },
                },
                expected_status=200,
            )
            assert asked_img["model_used"] == "claude-sonnet-5-5"

            # 5) POST /v1/ask unknown -> creates expert task -> GET/POST expert-tasks flow
            unknown = _assert_openapi(
                spec,
                client,
                method="POST",
                path="/v1/ask",
                headers=auth,
                json_body={"question": "Does the platform offer native quantum teleportation?"},
                expected_status=200,
            )
            assert unknown["status"] == "unknown"
            exp_id = unknown["expert_task_id"]
            assert exp_id is not None

            listed = _assert_openapi(
                spec,
                client,
                method="GET",
                path="/v1/expert-tasks?status=open",
                headers=auth,
                expected_status=200,
            )
            assert any(t["task_id"] == exp_id for t in listed["tasks"])

            manual_exp = _assert_openapi(
                spec,
                client,
                method="POST",
                path="/v1/expert-tasks",
                headers=auth,
                json_body={"question": "Can invoices use custom TTF fonts?", "source": "api"},
                expected_status=201,
            )
            manual_id = manual_exp["task"]["task_id"]

            _assert_openapi(
                spec,
                client,
                method="GET",
                path=f"/v1/expert-tasks/{manual_id}",
                headers=auth,
                expected_status=200,
            )
            answered_exp = _assert_openapi(
                spec,
                client,
                method="POST",
                path=f"/v1/expert-tasks/{manual_id}/answer",
                headers=auth,
                json_body={
                    "answer_markdown": "Custom invoice TTF fonts require a custom template build.",
                    "author": "Consultant",
                    "publish_to_memory": True,
                },
                expected_status=200,
            )
            assert answered_exp["published_chunk_id"] == f"chk_exp_{manual_id}"

            # 6) GET /v1/articles/{id} (200 + 404) & GET /v1/freshness (200)
            art = _assert_openapi(
                spec,
                client,
                method="GET",
                path="/v1/articles/5000701001",
                headers=auth,
                expected_status=200,
            )
            assert art["article_id"] == "5000701001"
            assert len(art["images"]) == 1

            _assert_openapi(
                spec,
                client,
                method="GET",
                path="/v1/articles/missing-999999",
                headers=auth,
                expected_status=404,
            )

            fresh = _assert_openapi(
                spec,
                client,
                method="GET",
                path="/v1/freshness",
                headers=auth,
                expected_status=200,
            )
            assert fresh["counts"]["active_articles"] == 14
            assert fresh["last_sync_status"] == "never_run"

            # 7) Error paths: 401 unauthorized, 422 validation error, 429 rate limited
            _assert_openapi(
                spec,
                client,
                method="POST",
                path="/v1/ask",
                headers={"X-API-Key": "bad-key"},
                json_body={"question": "hello"},
                expected_status=401,
                validate_req=False,
            )
            _assert_openapi(
                spec,
                client,
                method="POST",
                path="/v1/ask",
                headers=auth,
                json_body={"question": ""},
                expected_status=422,
                validate_req=False,
            )

            # Trigger 429 rate_limited cleanly with low limiter threshold.
            app.state.rate_limiter.max_requests_per_min = 1
            app.state.rate_limiter.reset()
            _assert_openapi(
                spec,
                client,
                method="GET",
                path="/v1/freshness",
                headers=auth,
                expected_status=200,
            )
            limited_resp = client.get("/v1/freshness", headers=auth)
            assert limited_resp.status_code == 429
            assert limited_resp.json()["error"]["code"] == "rate_limited"
            assert "Retry-After" in limited_resp.headers
    finally:
        get_settings.cache_clear()


async def test_live_ask_fails_cleanly_without_api_key_when_fixture_mode_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ANTHROPIC_API_KEY is missing and USE_FIXTURE_LLM=false, /v1/ask returns 503."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("TASK1_API_KEY", API_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("USE_FIXTURE_LLM", "false")
    get_settings.cache_clear()

    app = create_app()
    app.state.embedder = FastEmbedProvider(model_name="BAAI/bge-small-en-v1.5")

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/v1/ask",
                headers={"X-API-Key": API_KEY},
                json={"question": "How do I cancel?"},
            )
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "upstream_unavailable"
    finally:
        get_settings.cache_clear()
