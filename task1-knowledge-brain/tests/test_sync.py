from __future__ import annotations

import asyncio
import io
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from pathlib import Path

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openapi_core import OpenAPI
from openapi_core.testing import MockRequest, MockResponse
from PIL import Image

from app.answer.expert import ExpertTaskStore
from app.answer.pipeline import build_degraded_search_result
from app.api.articles import router as articles_router
from app.config import Settings, get_settings
from app.crawl.db import CrawlDatabase
from app.crawl.fetcher import FetchResult, PoliteFetcher
from app.crawl.runner import CrawlRunner
from app.crawl.scheduler import DailySyncScheduler
from app.crawl.sync import DailySyncService
from app.memory.index import MemoryIndex, MemoryIndexer, SearchHit
from app.memory.vision import FixtureVisionClient, VisionCaptioner
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard
from app.ui.router import router as ui_router

REPO_ROOT = Path(__file__).resolve().parents[2]


class TinyEmbedder:
    """Small deterministic vector provider for sync transaction tests."""

    @property
    def model_name(self) -> str:
        return "fixture-sync-vector"

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class MutableHelpCenter:
    def __init__(self, base_url: str, article_count: int, *, with_image: bool = False) -> None:
        self.base_url = base_url
        self.urls: list[str] = []
        self.pages: dict[str, str] = {}
        self.lastmods: dict[str, str] = {}
        self.statuses: dict[str, int] = {}
        self.sitemap_mode = "valid"
        self.sitemap_gets = 0
        self.image_bytes = b""
        for number in range(1001, 1001 + article_count):
            url = self.article_url(number)
            self.add_article(
                number,
                f"Original support guidance for article {number} includes amberunique{number}.",
                with_image=with_image and number == 1001,
            )
            self.urls.append(url)

        if with_image:
            image_buffer = io.BytesIO()
            Image.new("RGB", (120, 90), (45, 95, 160)).save(image_buffer, format="PNG")
            self.image_bytes = image_buffer.getvalue()

    def article_url(self, number: int) -> str:
        return f"{self.base_url}/support/solutions/articles/{number}/sync-article-{number}"

    @property
    def sitemap_url(self) -> str:
        return f"{self.base_url}/support/sitemap.xml"

    def add_article(self, number: int, text: str, *, with_image: bool = False) -> str:
        url = self.article_url(number)
        image_html = (
            f'<img src="{self.base_url}/images/settings.png" alt="Settings form screenshot">'
            if with_image
            else ""
        )
        self.pages[url] = (
            "<!doctype html><html><head><title>Support article "
            f"{number}</title></head><body><div id='article-body'>"
            f"<h1>Support article {number}</h1><p>{text}</p>{image_html}"
            "</div></body></html>"
        )
        self.lastmods.setdefault(url, "2026-12-01T00:00:00Z")
        return url

    def update_article(self, number: int, text: str, *, lastmod: str) -> str:
        url = self.article_url(number)
        image_html = (
            f'<img src="{self.base_url}/images/settings.png" alt="Settings form screenshot">'
            if "<img" in self.pages[url]
            else ""
        )
        self.pages[url] = (
            "<!doctype html><html><head><title>Support article "
            f"{number}</title></head><body><div id='article-body'>"
            f"<h1>Support article {number}</h1><p>{text}</p>{image_html}"
            "</div></body></html>"
        )
        self.lastmods[url] = lastmod
        return url

    def sitemap_xml(self, urls: list[str] | None = None) -> bytes:
        entries = urls if urls is not None else self.urls
        rows = "".join(
            f"<url><loc>{url}</loc><lastmod>{self.lastmods[url]}</lastmod></url>" for url in entries
        )
        return f"<urlset>{rows}</urlset>".encode()

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(404, request=request)
        if path == "/support/sitemap.xml":
            self.sitemap_gets += 1
            if self.sitemap_mode == "unavailable":
                return httpx.Response(503, text="offline", request=request)
            if self.sitemap_mode == "invalid":
                return httpx.Response(200, text="<html>not a sitemap</html>", request=request)
            if self.sitemap_mode == "empty":
                return httpx.Response(200, text="<urlset></urlset>", request=request)
            if self.sitemap_mode == "shrunken":
                return httpx.Response(200, content=self.sitemap_xml(self.urls[:4]), request=request)
            return httpx.Response(200, content=self.sitemap_xml(), request=request)
        if path == "/images/settings.png":
            return httpx.Response(
                200,
                content=self.image_bytes,
                headers={"content-type": "image/png"},
                request=request,
            )

        url = f"{request.url.scheme}://{request.url.host}{path}"
        if url not in self.pages:
            url = next((candidate for candidate in self.pages if candidate.endswith(path)), url)
        status = self.statuses.get(url, 200)
        if status != 200:
            return httpx.Response(status, request=request)
        etag = f'"{self.lastmods[url]}"'
        if request.headers.get("if-none-match") == etag:
            return httpx.Response(304, headers={"etag": etag}, request=request)
        return httpx.Response(
            200,
            text=self.pages[url],
            headers={"content-type": "text/html; charset=utf-8", "etag": etag},
            request=request,
        )


async def _no_sleep(_: float) -> None:
    return None


@dataclass
class SyncRuntime:
    center: MutableHelpCenter
    fetcher: PoliteFetcher
    client: httpx.AsyncClient
    db_path: Path
    images_dir: Path
    embedder: TinyEmbedder
    index: MemoryIndex

    async def seed_complete_crawl(
        self,
        *,
        index_articles: bool = True,
        limit: int | None = None,
    ) -> None:
        crawler = CrawlRunner(
            db=CrawlDatabase(self.db_path),
            fetcher=self.fetcher,
            images_dir=self.images_dir,
            sitemap_url=self.center.sitemap_url,
            batch_size=10,
            batch_pause_s=0.0,
            concurrency=2,
        )
        outcome = await crawler.run(limit=limit, log_fn=lambda _message: None)
        assert outcome.status == "completed"
        assert outcome.target_limit == limit
        if index_articles:
            indexer = MemoryIndexer(
                db_path=self.db_path,
                embedder=self.embedder,
            )
            await indexer.index_all(run_id="sync-test-seed", include_captions=False)

    def service(
        self,
        *,
        min_baseline_articles: int = 1,
        captioner: VisionCaptioner | None = None,
    ) -> DailySyncService:
        return DailySyncService(
            db_path=self.db_path,
            images_dir=self.images_dir,
            sitemap_url=self.center.sitemap_url,
            fetcher=self.fetcher,
            embedder=self.embedder,
            captioner=captioner,
            min_baseline_articles=min_baseline_articles,
            revalidate_threshold=100,
        )


@asynccontextmanager
async def _runtime(
    tmp_path: Path,
    *,
    article_count: int = 6,
    with_image: bool = False,
) -> AsyncIterator[SyncRuntime]:
    center = MutableHelpCenter("http://support.test", article_count, with_image=with_image)
    if with_image:
        image_buffer = io.BytesIO()
        Image.new("RGB", (120, 90), (45, 95, 160)).save(image_buffer, format="PNG")
        center.image_bytes = image_buffer.getvalue()
    client = httpx.AsyncClient(transport=httpx.MockTransport(center.handle), follow_redirects=True)
    fetcher = PoliteFetcher(
        contact_email="sync-test@example.com",
        concurrency=2,
        min_delay_s=0.0,
        max_delay_s=0.0,
        max_attempts=1,
        base_backoff_s=0.0,
        timeout_s=1.0,
        client=client,
        sleep_fn=_no_sleep,
    )
    data_dir = tmp_path / "data"
    runtime = SyncRuntime(
        center=center,
        fetcher=fetcher,
        client=client,
        db_path=data_dir / "kb.sqlite",
        images_dir=data_dir / "images",
        embedder=TinyEmbedder(),
        index=MemoryIndex(data_dir / "kb.sqlite"),
    )
    try:
        yield runtime
    finally:
        await client.aclose()


async def _search(runtime: SyncRuntime, query: str) -> list[SearchHit]:
    return await runtime.index.search(
        query=query,
        query_vector=None,
        top_k=8,
        mode="keyword",
        embedding_model=runtime.embedder.model_name,
    )


async def _new_captioner(runtime: SyncRuntime, tmp_path: Path) -> tuple[VisionCaptioner, Path]:
    logger_path = tmp_path / "llm_calls.sqlite"
    logger = LLMCallLogger(logger_path)
    await logger.init_schema()
    captioner = VisionCaptioner(
        kb_db_path=runtime.db_path,
        client=FixtureVisionClient(),
        pricing=load_pricing(REPO_ROOT / "pricing.json"),
        usd_inr=85.0,
        llm_logger=logger,
        spend_guard=SpendGuard(logger=logger, max_spend_inr=100.0),
        prompt_registry=PromptRegistry(REPO_ROOT / "prompts"),
        model="claude-haiku-5-5",
        max_attempts=1,
        sleep_fn=_no_sleep,
    )
    return captioner, logger_path


@pytest.mark.asyncio
async def test_mutable_help_center_add_update_failure_and_confirmed_removal(
    tmp_path: Path,
) -> None:
    async with _runtime(tmp_path) as runtime:
        await runtime.seed_complete_crawl()
        initial = await _search(runtime, "amberunique1001")
        assert initial
        store = ExpertTaskStore(runtime.db_path)
        linked_task = await store.create_task(
            question="How does article 1001 work?",
            retrieved_snapshot=[initial[0]],
        )

        article_one = runtime.center.update_article(
            1001,
            "Changed guidance now contains cobaltunique1001 for the account page.",
            lastmod="2026-12-02T00:00:00Z",
        )
        new_url = runtime.center.add_article(
            1007,
            "New article content contains violetunique1007 for account setup.",
        )
        runtime.center.urls.append(new_url)
        first_sync = await runtime.service().run_sync()
        assert first_sync.status == "healthy"
        assert first_sync.added == 1
        assert first_sync.updated == 1
        added_hits = await _search(runtime, "violetunique1007")
        assert added_hits
        added_answer = await build_degraded_search_result(
            question="violetunique1007",
            hits=added_hits,
            memory_index=runtime.index,
            expert_store=ExpertTaskStore(runtime.db_path),
            err_label="fixture outage",
        )
        assert "violetunique1007" in added_answer.answer_markdown
        assert any(citation.article_id == "1007" for citation in added_answer.citations)
        assert await _search(runtime, "cobaltunique1001")
        assert not await _search(runtime, "amberunique1001")
        flagged_after_edit = await store.get_task(linked_task.task_id)
        assert flagged_after_edit is not None
        assert flagged_after_edit.status == "needs_review"

        before_failed_edit = await CrawlDatabase(runtime.db_path).get_page(article_one)
        assert before_failed_edit is not None
        runtime.center.update_article(
            1001,
            "Failed replacementunique must never become visible in the active index.",
            lastmod="2026-12-03T00:00:00Z",
        )
        runtime.center.statuses[article_one] = 503
        failed_sync = await runtime.service().run_sync()
        runtime.center.statuses.pop(article_one)
        assert failed_sync.status == "failed"
        assert failed_sync.failed == 1
        fail_app = FastAPI()
        fail_app.include_router(articles_router)
        fail_app.include_router(ui_router)
        fail_app.state.memory_index = runtime.index
        fail_app.state.expert_store = store
        fail_app.state.embedder = runtime.embedder
        fail_settings = Settings(
            data_dir=runtime.db_path.parent,
            crawl_sitemap_url=runtime.center.sitemap_url,
            crawl_contact_email="sync-test@example.com",
            task1_api_key="test-sync-key",
        )
        fail_app.dependency_overrides[get_settings] = lambda: fail_settings
        with TestClient(fail_app) as fail_client:
            fail_api = fail_client.get("/v1/freshness", headers={"X-API-Key": "test-sync-key"})
            assert fail_api.status_code == 200
            assert fail_api.json()["last_sync_status"] == "failed"
            assert fail_api.json()["history"][0]["status"] == "failed"
            fail_ui = fail_client.get("/freshness")
            assert fail_ui.status_code == 200
            assert "badge-failed" in fail_ui.text
            assert "HTTP 503" in fail_ui.text
        after_failed_edit = await CrawlDatabase(runtime.db_path).get_page(article_one)
        assert after_failed_edit is not None
        assert after_failed_edit.content_hash == before_failed_edit.content_hash
        assert await _search(runtime, "cobaltunique1001")
        assert not await _search(runtime, "replacementunique")

        article_two = runtime.center.article_url(1002)
        page_two_hits = await _search(runtime, "amberunique1002")
        removal_task = await store.create_task(
            question="How does article 1002 work?",
            retrieved_snapshot=[page_two_hits[0]],
        )
        runtime.center.urls.remove(article_two)
        still_live = await runtime.service().run_sync()
        assert still_live.status == "healthy"
        assert still_live.removed == 0
        assert await _search(runtime, "amberunique1002")

        runtime.center.statuses[article_two] = 410
        confirmed_removal = await runtime.service().run_sync()
        assert confirmed_removal.status == "healthy"
        assert confirmed_removal.removed == 1
        removed_hits = await _search(runtime, "amberunique1002")
        assert not removed_hits
        removed_answer = await build_degraded_search_result(
            question="amberunique1002",
            hits=removed_hits,
            memory_index=runtime.index,
            expert_store=store,
            err_label="fixture outage",
        )
        assert "amberunique1002" not in removed_answer.answer_markdown
        assert removed_answer.citations == []
        flagged_after_removal = await store.get_task(removal_task.task_id)
        assert flagged_after_removal is not None
        assert flagged_after_removal.status == "needs_review"

        async with aiosqlite.connect(runtime.db_path) as db:
            async with db.execute(
                "SELECT status FROM pages WHERE url = ?", (article_two,)
            ) as cursor:
                page_status = await cursor.fetchone()
            async with db.execute(
                "SELECT COUNT(*) FROM chunks WHERE article_id = '1002' AND status = 'active'"
            ) as cursor:
                active_removed_chunks = await cursor.fetchone()
        assert page_status is not None and page_status[0] == "removed"
        assert active_removed_chunks is not None and active_removed_chunks[0] == 0

        article_three = runtime.center.article_url(1003)
        runtime.center.urls.remove(article_three)
        runtime.center.statuses[article_three] = 404
        confirmed_404 = await runtime.service().run_sync()
        assert confirmed_404.status == "healthy"
        assert confirmed_404.removed == 1
        assert not await _search(runtime, "amberunique1003")


@pytest.mark.asyncio
async def test_invalid_empty_unavailable_and_shrunken_sitemaps_preserve_kb(
    tmp_path: Path,
) -> None:
    async with _runtime(tmp_path) as runtime:
        await runtime.seed_complete_crawl()
        before = await _search(runtime, "amberunique1001")
        assert before
        before_page = await CrawlDatabase(runtime.db_path).get_page(runtime.center.urls[0])
        assert before_page is not None

        for mode in ("invalid", "empty", "unavailable", "shrunken"):
            runtime.center.sitemap_mode = mode
            outcome = await runtime.service().run_sync()
            assert outcome.status == "suspicious"
            assert "KB preserved" in outcome.notes
            current = await _search(runtime, "amberunique1001")
            assert current
            current_page = await CrawlDatabase(runtime.db_path).get_page(runtime.center.urls[0])
            assert current_page is not None
            assert current_page.content_hash == before_page.content_hash


@pytest.mark.asyncio
async def test_empty_and_twenty_article_sample_are_guarded_for_cli_ui_and_scheduler(
    tmp_path: Path,
) -> None:
    spec = OpenAPI.from_file_path(str(REPO_ROOT / "contracts" / "task1.openapi.yaml"))

    async with _runtime(tmp_path / "empty", article_count=0) as empty:
        empty_outcome = await empty.service().run_sync()
        assert empty_outcome.status == "skipped"
        assert "baseline guard" in empty_outcome.notes.lower()
        assert empty.center.sitemap_gets == 0

    async with _runtime(tmp_path / "sample", article_count=20) as sample:
        await sample.seed_complete_crawl(index_articles=False)
        sitemap_fetches_after_sample_crawl = sample.center.sitemap_gets
        service = sample.service(min_baseline_articles=21)
        direct_outcome = await service.run_sync()
        assert direct_outcome.status == "skipped"
        assert "baseline guard" in direct_outcome.notes.lower()
        assert sample.center.sitemap_gets == sitemap_fetches_after_sample_crawl

        scheduler = DailySyncScheduler(interval_s=1.0, sync_fn=service.run_sync)
        scheduler.start()
        await asyncio.sleep(1.1)
        await scheduler.stop()
        assert sample.center.sitemap_gets == sitemap_fetches_after_sample_crawl

        settings = Settings(
            data_dir=sample.db_path.parent,
            crawl_sitemap_url=sample.center.sitemap_url,
            crawl_contact_email="sync-test@example.com",
            crawl_min_delay_s=0.0,
            crawl_max_delay_s=0.0,
            sync_min_baseline_articles=21,
            task1_api_key="test-sync-key",
        )
        app = FastAPI()
        app.include_router(articles_router)
        app.include_router(ui_router)
        app.state.memory_index = sample.index
        app.state.expert_store = ExpertTaskStore(sample.db_path)
        app.state.embedder = sample.embedder
        app.dependency_overrides[get_settings] = lambda: settings
        with TestClient(app) as client:
            api_fresh = client.get("/v1/freshness", headers={"X-API-Key": "test-sync-key"})
            assert api_fresh.status_code == 200
            spec.validate_response(
                MockRequest("http://localhost:8001", "get", "/v1/freshness"),
                MockResponse(
                    api_fresh.text.encode("utf-8"),
                    status_code=api_fresh.status_code,
                    headers={"content-type": "application/json"},
                ),
            )
            payload = api_fresh.json()
            assert payload["last_sync_status"] == "skipped"
            assert payload["history"][0]["status"] == "skipped"
            assert "baseline guard" in (payload["history"][0]["notes"] or "").lower()

            page = client.get("/freshness")
            assert page.status_code == 200
            assert 'type="submit" disabled' in page.text
            assert "badge-skipped" in page.text
            assert "baseline guard" in page.text.lower()

            manual = client.post("/ui/sync", headers={"HX-Request": "true"})
            assert manual.status_code == 200
            assert "Sync skipped" in manual.text
            assert "badge-skipped" in manual.text
        assert sample.center.sitemap_gets == sitemap_fetches_after_sample_crawl

    # Even with >= 21 parsed pages, a capped crawl (target_limit=25) cannot authorize full sync!
    async with _runtime(tmp_path / "capped25", article_count=25) as capped:
        await capped.seed_complete_crawl(index_articles=False, limit=25)
        fetches_before = capped.center.sitemap_gets
        capped_service = capped.service(min_baseline_articles=21)
        capped_outcome = await capped_service.run_sync()
        assert capped_outcome.status == "skipped"
        assert "unlimited crawl" in capped_outcome.notes.lower()
        assert capped.center.sitemap_gets == fetches_before

        capped_settings = Settings(
            data_dir=capped.db_path.parent,
            crawl_sitemap_url=capped.center.sitemap_url,
            crawl_contact_email="sync-test@example.com",
            crawl_min_delay_s=0.0,
            crawl_max_delay_s=0.0,
            sync_min_baseline_articles=21,
            task1_api_key="test-sync-key",
        )
        capped_app = FastAPI()
        capped_app.include_router(articles_router)
        capped_app.include_router(ui_router)
        capped_app.state.memory_index = capped.index
        capped_app.state.expert_store = ExpertTaskStore(capped.db_path)
        capped_app.state.embedder = capped.embedder
        capped_app.dependency_overrides[get_settings] = lambda: capped_settings
        with TestClient(capped_app) as client:
            capped_page = client.get("/freshness")
            assert capped_page.status_code == 200
            assert 'type="submit" disabled' in capped_page.text
            assert "badge-skipped" in capped_page.text
            capped_api = client.get("/v1/freshness", headers={"X-API-Key": "test-sync-key"})
            assert capped_api.status_code == 200
            assert capped_api.json()["counts"]["active_articles"] == 25
            assert capped_api.json()["last_sync_status"] == "skipped"


@pytest.mark.asyncio
async def test_interrupted_sync_resumes_unfinished_items(tmp_path: Path) -> None:
    async with _runtime(tmp_path) as runtime:
        await runtime.seed_complete_crawl()
        first_added = runtime.center.add_article(1007, "Resume-token-1007 survives a restart.")
        second_added = runtime.center.add_article(1008, "Resume-token-1008 survives a restart.")
        runtime.center.urls.extend([first_added, second_added])

        interrupt_client = httpx.AsyncClient(
            transport=httpx.MockTransport(runtime.center.handle), follow_redirects=True
        )

        class InterruptOnceFetcher(PoliteFetcher):
            interrupted = False

            async def fetch(
                self,
                url: str,
                *,
                etag: str | None = None,
                last_modified: str | None = None,
                check_robots: bool = True,
                track_circuit: bool = True,
            ) -> FetchResult:
                if url == first_added and not self.interrupted:
                    self.interrupted = True
                    raise asyncio.CancelledError
                return await super().fetch(
                    url,
                    etag=etag,
                    last_modified=last_modified,
                    check_robots=check_robots,
                    track_circuit=track_circuit,
                )

        interrupt_fetcher = InterruptOnceFetcher(
            contact_email="sync-test@example.com",
            concurrency=2,
            min_delay_s=0.0,
            max_delay_s=0.0,
            max_attempts=1,
            client=interrupt_client,
            sleep_fn=_no_sleep,
        )
        interrupted_service = DailySyncService(
            db_path=runtime.db_path,
            images_dir=runtime.images_dir,
            sitemap_url=runtime.center.sitemap_url,
            fetcher=interrupt_fetcher,
            embedder=runtime.embedder,
            min_baseline_articles=1,
        )
        with pytest.raises(asyncio.CancelledError):
            await interrupted_service.run_sync()

        resumed = await interrupted_service.run_sync()
        await interrupt_client.aclose()
        assert resumed.resumed is True
        assert resumed.status == "healthy"
        assert resumed.added == 2
        assert await _search(runtime, "resume-token-1007")
        assert await _search(runtime, "resume-token-1008")


@pytest.mark.asyncio
async def test_sync_reuses_cached_image_caption_after_article_edit(tmp_path: Path) -> None:
    async with _runtime(tmp_path, article_count=3, with_image=True) as runtime:
        await runtime.seed_complete_crawl(index_articles=False)
        captioner, logger_path = await _new_captioner(runtime, tmp_path)
        indexer = MemoryIndexer(
            db_path=runtime.db_path,
            embedder=runtime.embedder,
            captioner=captioner,
        )
        await indexer.index_all(run_id="sync-caption-prime", include_captions=True)
        with closing(sqlite3.connect(logger_path)) as connection:
            calls_before = int(connection.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0])
        assert calls_before == 1

        runtime.center.update_article(
            1001,
            "Updated text retains the original screenshot and adds captioncachetoken.",
            lastmod="2026-12-02T00:00:00Z",
        )
        outcome = await runtime.service(captioner=captioner).run_sync()
        with closing(sqlite3.connect(logger_path)) as connection:
            calls_after = int(connection.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0])
        assert outcome.updated == 1
        assert calls_after == calls_before
