from __future__ import annotations

import asyncio
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.crawl.db import CrawlDatabase, CrawlRunRecord, PageKind, PageRecord
from app.crawl.fetcher import (
    CircuitBreakerTrippedError,
    KillSwitchTriggeredError,
    PoliteFetcher,
    estimate_crawl_duration_s,
)
from app.crawl.images import process_article_images
from app.crawl.parser import classify_url, parse_html_page


@dataclass(frozen=True)
class SitemapEntry:
    """Single URL entry parsed from sitemap.xml."""

    url: str
    kind: PageKind
    lastmod: str | None


def parse_sitemap_xml(xml_text: str) -> list[SitemapEntry]:
    """Parse sitemap.xml (<urlset>), preserving <lastmod> and URL classification."""
    stripped = xml_text.strip()
    is_html = stripped.lower().startswith("<!doctype html") or "<html" in stripped[:300].lower()
    if not stripped or is_html:
        raise ValueError("Expected XML sitemap but received HTML or empty response.")

    root = ET.fromstring(stripped)
    if root.tag.rsplit("}", 1)[-1] != "urlset":
        raise ValueError("Expected an XML sitemap with a urlset root.")
    ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    ns = {"sm": ns_uri} if ns_uri else {}

    url_nodes = root.findall(".//sm:url", ns) if ns else root.findall(".//url")
    entries: list[SitemapEntry] = []
    for node in url_nodes:
        loc_el = node.find("sm:loc", ns) if ns else node.find("loc")
        if loc_el is None or not loc_el.text:
            continue
        loc = loc_el.text.strip()
        lm_el = node.find("sm:lastmod", ns) if ns else node.find("lastmod")
        lastmod = lm_el.text.strip() if lm_el is not None and lm_el.text else None
        entries.append(SitemapEntry(url=loc, kind=classify_url(loc), lastmod=lastmod))

    if not entries:
        raise ValueError("Sitemap XML contained zero <url> entries.")
    return entries


@dataclass
class CrawlOutcome:
    """Structured result returned by CrawlRunner for CLI and tests."""

    run_id: str
    status: str
    dry_run: bool
    target_limit: int | None
    estimated_seconds: float
    discovered_count: int
    fetched_count: int
    parsed_count: int
    skipped_count: int
    failed_count: int
    images_saved: int
    planned_urls: list[str]
    notes: str = ""


class CrawlRunner:
    """Coordinates polite discovery, batched fetching, parsing, image storage, and resume."""

    def __init__(
        self,
        *,
        db: CrawlDatabase,
        fetcher: PoliteFetcher,
        images_dir: Path,
        sitemap_url: str,
        batch_size: int = 40,
        batch_pause_s: float = 5.0,
        concurrency: int = 2,
    ) -> None:
        self.db = db
        self.fetcher = fetcher
        self.images_dir = images_dir
        self.sitemap_url = sitemap_url
        self.batch_size = batch_size
        self.batch_pause_s = batch_pause_s
        self.concurrency = max(1, min(concurrency, 2))

    async def discover_entries(self, *, limit: int | None) -> list[SitemapEntry]:
        """Fetch sitemap.xml politely, order articles first, and enforce run limit."""
        resp = await self.fetcher.fetch(
            self.sitemap_url,
            check_robots=True,
            track_circuit=False,
        )
        entries = parse_sitemap_xml(resp.text)
        # Prioritize articles so small sample limits (--limit 20) test full article extraction.
        articles = [e for e in entries if e.kind == "article"]
        others = [e for e in entries if e.kind != "article"]
        ordered = articles + others
        if limit is not None:
            return ordered[:limit]
        return ordered

    async def run(
        self,
        *,
        limit: int | None = None,
        dry_run: bool = False,
        resume: bool = False,
        log_fn: Callable[[str], None] | None = None,
    ) -> CrawlOutcome:
        """Execute a dry-run, fresh crawl, or resume of the latest incomplete run."""
        emit: Callable[[str], None] = log_fn if log_fn is not None else print

        if resume:
            resumable: CrawlRunRecord | None = await self.db.get_latest_resumable_run()
            if resumable is None:
                return CrawlOutcome(
                    run_id="none",
                    status="nothing_to_resume",
                    dry_run=dry_run,
                    target_limit=limit,
                    estimated_seconds=0.0,
                    discovered_count=0,
                    fetched_count=0,
                    parsed_count=0,
                    skipped_count=0,
                    failed_count=0,
                    images_saved=0,
                    planned_urls=[],
                    notes="No incomplete crawl run found in SQLite.",
                )

            run_id = resumable.run_id
            effective_limit = resumable.target_limit
            await self.db.mark_run_resumed(run_id)
            all_items = await self.db.get_run_all_pages(run_id)
            pending_pages = await self.db.get_run_pending_pages(run_id)
            already_done = len(all_items) - len(pending_pages)
            eta = estimate_crawl_duration_s(
                num_pages=len(pending_pages),
                min_delay_s=self.fetcher.min_delay_s,
                max_delay_s=self.fetcher.max_delay_s,
                batch_size=self.batch_size,
                batch_pause_s=self.batch_pause_s,
            )
            emit(
                f"Resuming run {run_id} (target_limit={effective_limit}, "
                f"already_parsed={already_done}, remaining={len(pending_pages)}, eta~{eta}s)"
            )
            if dry_run:
                return CrawlOutcome(
                    run_id=run_id,
                    status="dry_run",
                    dry_run=True,
                    target_limit=effective_limit,
                    estimated_seconds=eta,
                    discovered_count=len(all_items),
                    fetched_count=resumable.fetched_count,
                    parsed_count=already_done,
                    skipped_count=already_done,
                    failed_count=resumable.failed_count,
                    images_saved=resumable.images_saved,
                    planned_urls=[p.url for p in pending_pages],
                )

            return await self._execute_queue(
                run_id=run_id,
                pending_pages=pending_pages,
                target_limit=effective_limit,
                discovered_count=len(all_items),
                initial_fetched=resumable.fetched_count,
                initial_parsed=already_done,
                initial_skipped=already_done,
                initial_failed=resumable.failed_count,
                initial_images=resumable.images_saved,
                estimated_seconds=eta,
                emit=emit,
            )

        # Fresh discovery path
        entries = await self.discover_entries(limit=limit)
        eta = estimate_crawl_duration_s(
            num_pages=len(entries),
            min_delay_s=self.fetcher.min_delay_s,
            max_delay_s=self.fetcher.max_delay_s,
            batch_size=self.batch_size,
            batch_pause_s=self.batch_pause_s,
        )
        run_id = f"crawl-{uuid.uuid4().hex[:12]}"
        emit(
            f"Discovered {len(entries)} URL(s) (limit={limit}); "
            f"estimated crawl time ~{eta}s (batches of {self.batch_size})"
        )

        if dry_run:
            # Verify robots.txt upfront without mutating pages/images.
            allowed_urls: list[str] = []
            for entry in entries:
                policy = await self.fetcher.get_robots_policy(entry.url)
                if policy.is_allowed(entry.url):
                    allowed_urls.append(entry.url)
            return CrawlOutcome(
                run_id=run_id,
                status="dry_run",
                dry_run=True,
                target_limit=limit,
                estimated_seconds=eta,
                discovered_count=len(entries),
                fetched_count=0,
                parsed_count=0,
                skipped_count=0,
                failed_count=0,
                images_saved=0,
                planned_urls=allowed_urls,
            )

        await self.db.create_run(
            run_id=run_id,
            sitemap_url=self.sitemap_url,
            target_limit=limit,
            urls=[(e.url, e.kind, e.lastmod) for e in entries],
        )
        pending_pages = await self.db.get_run_pending_pages(run_id)
        all_items = await self.db.get_run_all_pages(run_id)
        skipped_existing = len(all_items) - len(pending_pages)

        return await self._execute_queue(
            run_id=run_id,
            pending_pages=pending_pages,
            target_limit=limit,
            discovered_count=len(all_items),
            initial_fetched=0,
            initial_parsed=0,
            initial_skipped=skipped_existing,
            initial_failed=0,
            initial_images=0,
            estimated_seconds=eta,
            emit=emit,
        )

    async def _execute_queue(
        self,
        *,
        run_id: str,
        pending_pages: list[PageRecord],
        target_limit: int | None,
        discovered_count: int,
        initial_fetched: int,
        initial_parsed: int,
        initial_skipped: int,
        initial_failed: int,
        initial_images: int,
        estimated_seconds: float,
        emit: object,
    ) -> CrawlOutcome:
        fetched_count = initial_fetched
        parsed_count = initial_parsed
        skipped_count = initial_skipped
        failed_count = initial_failed
        images_saved = initial_images

        pause_reason: str | None = None
        pause_notes = ""
        pause_event = asyncio.Event()
        worker_sem = asyncio.Semaphore(self.concurrency)
        state_lock = asyncio.Lock()

        async def process_one(page: PageRecord) -> None:
            nonlocal fetched_count, parsed_count, skipped_count, failed_count
            nonlocal images_saved, pause_reason, pause_notes

            if pause_event.is_set():
                return

            async with worker_sem:
                if pause_event.is_set():
                    return
                try:
                    self.fetcher.check_kill_switch()

                    # Resume parsing if process crashed after raw_html fetch.
                    if page.status == "fetched" and page.raw_html:
                        parsed = parse_html_page(
                            url=page.url,
                            html=page.raw_html,
                            kind=page.kind,
                            sitemap_lastmod=page.sitemap_lastmod,
                        )
                        await self.db.mark_page_parsed(
                            url=page.url,
                            article_id=parsed.article_id,
                            title=parsed.title,
                            category=parsed.category,
                            folder=parsed.folder,
                            markdown=parsed.markdown,
                            breadcrumbs=parsed.breadcrumbs,
                            updated_at_source=parsed.updated_at,
                            run_id=run_id,
                        )
                        saved = await process_article_images(
                            article_id=parsed.article_id,
                            page_url=page.url,
                            candidates=parsed.images,
                            fetcher=self.fetcher,
                            db=self.db,
                            images_dir=self.images_dir,
                        )
                        async with state_lock:
                            parsed_count += 1
                            images_saved += saved
                        return

                    res = await self.fetcher.fetch(
                        page.url,
                        etag=page.etag,
                        last_modified=page.last_modified,
                        check_robots=True,
                        track_circuit=True,
                    )

                    if res.not_modified:
                        await self.db.mark_page_not_modified(url=page.url, run_id=run_id)
                        async with state_lock:
                            skipped_count += 1
                        return

                    await self.db.mark_page_fetched(
                        url=page.url,
                        raw_html=res.text,
                        content_hash=res.content_hash,
                        etag=res.etag,
                        last_modified=res.last_modified,
                        run_id=run_id,
                    )
                    async with state_lock:
                        fetched_count += 1

                    parsed = parse_html_page(
                        url=page.url,
                        html=res.text,
                        kind=page.kind,
                        sitemap_lastmod=page.sitemap_lastmod,
                    )
                    await self.db.mark_page_parsed(
                        url=page.url,
                        article_id=parsed.article_id,
                        title=parsed.title,
                        category=parsed.category,
                        folder=parsed.folder,
                        markdown=parsed.markdown,
                        breadcrumbs=parsed.breadcrumbs,
                        updated_at_source=parsed.updated_at,
                        run_id=run_id,
                    )
                    saved = await process_article_images(
                        article_id=parsed.article_id,
                        page_url=page.url,
                        candidates=parsed.images,
                        fetcher=self.fetcher,
                        db=self.db,
                        images_dir=self.images_dir,
                    )
                    async with state_lock:
                        parsed_count += 1
                        images_saved += saved

                except KillSwitchTriggeredError as exc:
                    async with state_lock:
                        pause_reason = "paused_kill_switch"
                        pause_notes = str(exc)
                        pause_event.set()
                except CircuitBreakerTrippedError as exc:
                    await self.db.mark_page_failed(
                        url=page.url,
                        error=str(exc),
                        run_id=run_id,
                    )
                    async with state_lock:
                        failed_count += 1
                        pause_reason = "paused_circuit_breaker"
                        pause_notes = str(exc)
                        pause_event.set()
                except (httpx.HTTPError, Exception) as exc:
                    await self.db.mark_page_failed(
                        url=page.url,
                        error=str(exc),
                        run_id=run_id,
                    )
                    async with state_lock:
                        failed_count += 1

        total = len(pending_pages)
        for batch_start in range(0, total, self.batch_size):
            if pause_event.is_set():
                break
            batch = pending_pages[batch_start : batch_start + self.batch_size]
            tasks = [asyncio.create_task(process_one(page)) for page in batch]
            await asyncio.gather(*tasks)

            if pause_event.is_set():
                break
            if batch_start + self.batch_size < total and self.batch_pause_s > 0:
                if callable(emit):
                    emit(
                        f"Batch complete ({batch_start + len(batch)}/{total}); "
                        f"pausing {self.batch_pause_s}s before next batch."
                    )
                await asyncio.sleep(self.batch_pause_s)

        final_status = pause_reason or "completed"
        await self.db.finish_run(
            run_id=run_id,
            status=final_status,
            fetched_count=fetched_count,
            parsed_count=parsed_count,
            skipped_count=skipped_count,
            failed_count=failed_count,
            images_saved=images_saved,
            notes=pause_notes,
        )

        return CrawlOutcome(
            run_id=run_id,
            status=final_status,
            dry_run=False,
            target_limit=target_limit,
            estimated_seconds=estimated_seconds,
            discovered_count=discovered_count,
            fetched_count=fetched_count,
            parsed_count=parsed_count,
            skipped_count=skipped_count,
            failed_count=failed_count,
            images_saved=images_saved,
            planned_urls=[p.url for p in pending_pages],
            notes=pause_notes,
        )


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")
