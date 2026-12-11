from __future__ import annotations

import ast
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.answer.pipeline import FixtureAnswerClient
from app.config import get_settings
from app.main import create_app
from app.mcp.server import McpHttpConfig, Task1HttpError, create_mcp_server
from app.memory.embeddings import FastEmbedProvider
from app.memory.index import MemoryIndexer
from app.memory.vision import VisionCaptioner
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard
from tests.fixtures.kb_sample.pack import populate_fixture_crawl_db

REPO_ROOT = Path(__file__).resolve().parents[2]
API_KEY = "test-ui-mcp-key"


async def test_ui_scripted_demo_chat_screenshot_upload_feedback_and_expert_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full Jinja2 + HTMX scripted demo with zero custom JS files."""
    # Ensure no custom JS files exist in app/ui outside vendored official HTMX.
    ui_dir = Path(__file__).resolve().parents[1] / "app" / "ui"
    js_files = [
        p.relative_to(ui_dir).as_posix() for p in ui_dir.rglob("*.js") if p.name != "htmx.min.js"
    ]
    assert js_files == []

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
    await indexer.index_all(run_id="ui-demo-seed", include_captions=True)

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("TASK1_API_KEY", API_KEY)
    monkeypatch.setenv("USE_FIXTURE_LLM", "true")
    get_settings.cache_clear()

    app = create_app()
    app.state.embedder = embedder
    app.state.answer_client = FixtureAnswerClient()
    app.state.vision_client = vision_client

    try:
        with TestClient(app) as client:
            # Verify chat screen, CSS, and vendored HTMX load cleanly.
            home = client.get("/chat")
            assert home.status_code == 200
            assert "Ask the Knowledge Brain" in home.text
            assert client.get("/static/styles.css").status_code == 200
            assert client.get("/static/vendor/htmx.min.js").status_code == 200

            # Step 1: Cited screenshot answer via HTMX /ui/ask + thumbnail fetch.
            ans_resp = client.post(
                "/ui/ask",
                headers={"HX-Request": "true"},
                data={
                    "question": (
                        "Which Stripe webhook event name and secret prefix appear in settings?"
                    ),
                    "routing_mode": "routed",
                },
            )
            assert ans_resp.status_code == 200
            assert "whsec_" in ans_resp.text
            assert "/ui/images/" in ans_resp.text
            img_path = "/ui/images/" + ans_resp.text.split("/ui/images/", 1)[1].split('"', 1)[0]
            img_fetch = client.get(img_path)
            assert img_fetch.status_code == 200
            assert img_fetch.headers["content-type"].startswith("image/")

            # Step 2: Feedback persistence via HTMX.
            fb_resp = client.post(
                "/ui/feedback",
                headers={"HX-Request": "true"},
                data={
                    "question": "Which Stripe webhook event name appears?",
                    "rating": "helpful",
                    "request_id": "ui-req-1",
                },
            )
            assert fb_resp.status_code == 200
            assert "Feedback saved" in fb_resp.text

            # Step 3: Optional screenshot file upload via /ui/ask.
            buf = BytesIO()
            Image.new("RGB", (80, 50), (245, 245, 245)).save(buf, format="PNG")
            up_resp = client.post(
                "/ui/ask",
                headers={"HX-Request": "true"},
                data={"question": "How do I enforce HTTPS SSL?", "routing_mode": "routed"},
                files={"screenshot": ("ssl.png", buf.getvalue(), "image/png")},
            )
            assert up_resp.status_code == 200
            assert "claude-sonnet-5-5" in up_resp.text

            # Step 4: Unanswerable question creates expert task visible on /expert screen.
            unknown_q = "Can custom webhooks trigger on cancelled member invoices automatically?"
            unk_resp = client.post(
                "/ui/ask",
                headers={"HX-Request": "true"},
                data={"question": unknown_q, "routing_mode": "routed"},
            )
            assert unk_resp.status_code == 200
            assert "badge-unknown" in unk_resp.text
            assert "exp-" in unk_resp.text
            task_id = "exp-" + unk_resp.text.split("exp-", 1)[1].split("<", 1)[0].split('"', 1)[0]

            queue_resp = client.get("/expert")
            assert queue_resp.status_code == 200
            assert task_id in queue_resp.text
            assert "What the Brain Found" in queue_resp.text

            # Step 5: Publish answer from the Expert Queue screen.
            pub_resp = client.post(
                f"/ui/expert/{task_id}/answer",
                headers={"HX-Request": "true"},
                data={
                    "author": "Asha (Support Lead)",
                    "answer_markdown": (
                        "Custom webhooks do not trigger automatically for cancelled member "
                        "invoices; connect Stripe subscription deletion webhooks instead."
                    ),
                },
            )
            assert pub_resp.status_code == 200
            assert "Published Expert Answer" in pub_resp.text
            assert "Asha (Support Lead)" in pub_resp.text

            # Step 6: Ask same question again -> answered and labeled Expert-Verified!
            reask = client.post(
                "/ui/ask",
                headers={"HX-Request": "true"},
                data={"question": unknown_q, "routing_mode": "routed"},
            )
            assert reask.status_code == 200
            assert "Expert-Verified" in reask.text
            assert "badge-answered" in reask.text

            with closing(sqlite3.connect(kb_db_path)) as conn:
                fb_cnt = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            assert int(fb_cnt) == 1
    finally:
        get_settings.cache_clear()


def test_mcp_server_has_no_internal_business_imports() -> None:
    """Enforce architectural boundary: thin MCP adapter must use HTTP REST only."""
    mcp_path = Path(__file__).resolve().parents[1] / "app" / "mcp" / "server.py"
    tree = ast.parse(mcp_path.read_text(encoding="utf-8"))
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    forbidden_prefixes = ("app.memory", "app.crawl", "app.answer", "app.api", "app.ui")
    violations = [m for m in imported_modules if m.startswith(forbidden_prefixes)]
    assert violations == [], f"MCP adapter must not import internal business modules: {violations}"


async def test_mcp_adapter_tools_call_task1_rest_api_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invoke search_kb, ask_kb, get_article, create_expert_task via MCPServer over HTTP."""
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
    await indexer.index_all(run_id="mcp-seed", include_captions=True)

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("TASK1_API_KEY", API_KEY)
    monkeypatch.setenv("USE_FIXTURE_LLM", "true")
    get_settings.cache_clear()

    app = create_app()
    app.state.embedder = embedder
    app.state.answer_client = FixtureAnswerClient()
    app.state.vision_client = vision_client

    # Run ASGI app lifecycle inside TestClient to initialize state, plus ASGITransport for httpx.
    with TestClient(app):
        transport = httpx.ASGITransport(app=app)
        mcp = create_mcp_server(
            config=McpHttpConfig(base_url="http://testserver", api_key=API_KEY),
            transport=transport,
        )
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {"search_kb", "ask_kb", "get_article", "create_expert_task"}

        search_res = cast(
            Any,
            await mcp.call_tool("search_kb", {"query": "Force HTTPS Redirect", "top_k": 3}),
        )
        assert search_res.structured_content["total"] >= 1

        ask_res = cast(
            Any,
            await mcp.call_tool("ask_kb", {"question": "How does search distance sorting work?"}),
        )
        assert ask_res.structured_content["status"] in ("answered", "partial")
        assert len(ask_res.structured_content["citations"]) >= 1

        art_res = cast(
            Any,
            await mcp.call_tool("get_article", {"article_id": "5000662041"}),
        )
        assert art_res.structured_content["article_id"] == "5000662041"

        exp_res = cast(
            Any,
            await mcp.call_tool(
                "create_expert_task",
                {"question": "Does it support SCIM provisioning?", "source": "mcp"},
            ),
        )
        assert exp_res.structured_content["task"]["source"] == "mcp"
        assert exp_res.structured_content["task"]["status"] == "open"

        # Verify HTTP 404 propagates cleanly when MCP requests a missing article.
        from mcp.server.mcpserver.exceptions import ToolError

        with pytest.raises(ToolError) as exc_info:
            await mcp.call_tool("get_article", {"article_id": "nonexistent-article"})
        assert "404" in str(exc_info.value) or isinstance(exc_info.value.__cause__, Task1HttpError)

    get_settings.cache_clear()
