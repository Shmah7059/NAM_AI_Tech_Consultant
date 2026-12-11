from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import aiosqlite
import httpx
from pydantic import BaseModel

from app.answer.expert import ExpertTaskStore
from app.crawl.db import CrawlDatabase, ImageRecord, PageRecord
from app.crawl.fetcher import (
    CircuitBreakerTrippedError,
    KillSwitchTriggeredError,
    PoliteFetcher,
)
from app.crawl.images import process_article_images
from app.crawl.parser import parse_html_page
from app.crawl.runner import SitemapEntry, parse_sitemap_xml
from app.memory.chunker import ImageChunkInput, chunk_article
from app.memory.embeddings import EmbeddingProvider
from app.memory.index import AtomicPageSwapSpec, MemoryIndex
from app.memory.vision import CaptionTaskInput, VisionCaptioner
from app.plumbing.spend_guard import SpendLimitExceededError


class SyncAlreadyRunningError(Exception):
    """Another process is syncing this knowledge base."""


class _StagedImages:
    def __init__(self) -> None:
        self.records: dict[str, ImageRecord] = {}

    async def upsert_image(self, image: ImageRecord) -> None:
        self.records[image.image_url] = image


def _failure_label(exc: Exception) -> str:
    # Exception messages may contain sensitive content.
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


def _now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _extract_paragraph_context(markdown: str, nearest_heading: str) -> str:
    if nearest_heading and nearest_heading in markdown:
        idx = markdown.find(nearest_heading)
        return markdown[idx : idx + 600]
    return markdown[:600]


class SyncOutcome(BaseModel):
    """Structured report produced by one daily/manual KB freshness sync."""

    run_id: str
    status: Literal["healthy", "suspicious", "skipped", "failed"]
    resumed: bool = False
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    failed: int = 0
    flagged_expert_tasks: int = 0
    baseline_url_count: int = 0
    discovered_url_count: int = 0
    notes: str = ""


class DailySyncService:
    """Resumable, idempotent diff-based KB sync with suspicious-sitemap & sample guards."""

    def __init__(
        self,
        *,
        db_path: Path,
        images_dir: Path,
        sitemap_url: str,
        fetcher: PoliteFetcher,
        embedder: EmbeddingProvider,
        captioner: VisionCaptioner | None = None,
        shrink_threshold: float = 0.20,
        revalidate_threshold: int = 100,
        min_baseline_articles: int = 21,
    ) -> None:
        self.db_path = db_path
        self.images_dir = images_dir
        self.sitemap_url = sitemap_url
        self.fetcher = fetcher
        self.embedder = embedder
        self.captioner = captioner
        self.shrink_threshold = shrink_threshold
        self.revalidate_threshold = revalidate_threshold
        self.min_baseline_articles = max(1, min_baseline_articles)

        self.crawl_db = CrawlDatabase(db_path)
        self.index = MemoryIndex(db_path)
        self.expert_store = ExpertTaskStore(db_path)

    async def _init_all_schemas(self) -> None:
        await self.crawl_db.init_schema()
        await self.index.init_schema()
        await self.expert_store.init_schema()

    async def _prepare_and_swap_article(
        self,
        *,
        run_id: str,
        url: str,
        sitemap_lastmod: str | None,
        existing: PageRecord | None,
        action: Literal["added", "updated"],
    ) -> None:
        """Prepare the complete replacement before updating the published article."""
        res = await self.fetcher.fetch(
            url,
            etag=existing.etag if existing else None,
            last_modified=existing.last_modified if existing else None,
            check_robots=True,
            track_circuit=True,
        )
        if (
            action == "updated"
            and existing
            and (res.not_modified or res.content_hash == existing.content_hash)
        ):
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute(
                    "UPDATE pages SET etag = COALESCE(?, etag), "
                    "last_modified = COALESCE(?, last_modified), sitemap_lastmod = ?, "
                    "fetched_at = ?, last_run_id = ? WHERE url = ?",
                    (res.etag, res.last_modified, sitemap_lastmod, _now_iso(), run_id, url),
                )
                await self._finish_item(db, run_id, url)
                await db.commit()
            return

        parsed = parse_html_page(
            url=url,
            html=res.text,
            kind="article",
            sitemap_lastmod=sitemap_lastmod,
        )
        if not parsed.markdown.strip():
            raise ValueError(f"Parsed article produced empty markdown: {url}")

        images = _StagedImages()
        await process_article_images(
            article_id=parsed.article_id,
            page_url=url,
            candidates=parsed.images,
            fetcher=self.fetcher,
            db=images,
            images_dir=self.images_dir,
        )
        saved: dict[str, list[ImageRecord]] = {}
        for image in images.records.values():
            if image.status == "failed":
                raise ValueError("An article image could not be downloaded or decoded.")
            if image.status == "saved" and image.sha256 and image.file_path:
                saved.setdefault(image.sha256, []).append(image)

        img_inputs: list[ImageChunkInput] = []
        if saved and self.captioner is None:
            raise ValueError("Image captioning is unavailable. Configure the vision client.")
        if self.captioner is not None and saved:
            results = await self.captioner.caption_batch(
                [
                    CaptionTaskInput(
                        sha256=sha,
                        file_path=Path(rows[0].file_path or ""),
                        article_id=parsed.article_id,
                        article_title=parsed.title,
                        nearest_heading=rows[0].nearest_heading or parsed.title,
                        paragraph_context=_extract_paragraph_context(
                            parsed.markdown, rows[0].nearest_heading
                        ),
                        alt_text=rows[0].alt_text,
                    )
                    for sha, rows in saved.items()
                ],
                run_id=run_id,
            )
            for result in results:
                if not result.caption.is_decorative:
                    img_inputs.extend(
                        ImageChunkInput(
                            image_sha256=result.sha256,
                            image_url=image.image_url,
                            nearest_heading=image.nearest_heading,
                            paragraph_index=image.paragraph_index,
                            alt_text=image.alt_text,
                            caption=result.caption,
                        )
                        for image in saved[result.sha256]
                    )

        chunks = chunk_article(
            article_id=parsed.article_id,
            page_url=url,
            title=parsed.title,
            category=parsed.category,
            folder=parsed.folder,
            markdown=parsed.markdown,
            article_hash=res.content_hash,
            images=img_inputs,
            status="active",
        )
        if not chunks:
            raise ValueError(f"Chunker produced zero chunks for {url}")

        # Build replacement embeddings BEFORE touching the existing DB article or vectors.
        vectors = await self.embedder.embed_documents([c.text for c in chunks])
        swap_spec = AtomicPageSwapSpec(
            url=url,
            kind="article",
            article_id=parsed.article_id,
            title=parsed.title,
            category=parsed.category,
            folder=parsed.folder,
            markdown=parsed.markdown,
            breadcrumbs=parsed.breadcrumbs,
            content_hash=res.content_hash,
            raw_html=res.text,
            etag=res.etag,
            last_modified=res.last_modified,
            sitemap_lastmod=sitemap_lastmod,
            updated_at_source=parsed.updated_at,
            fetched_at=_now_iso(),
            run_id=run_id,
        )

        async def checkpoint(db: aiosqlite.Connection) -> None:
            flagged = await self.expert_store.flag_tasks_for_article_change(
                db,
                article_id=parsed.article_id,
                new_hash=res.content_hash,
                reason=f"Linked source article {parsed.article_id} changed during sync.",
            )
            await self._finish_item(db, run_id, url, action, flagged)

        await self.index.atomic_swap_page_and_chunks(
            page=swap_spec,
            chunks=chunks,
            embedding_model=self.embedder.model_name,
            vectors=vectors,
            images=list(images.records.values()),
            checkpoint=checkpoint,
        )

    async def run_sync(self, *, resume: bool = False, revalidate_all: bool = False) -> SyncOutcome:
        # The separate SQLite lease serializes CLI and web workers while
        # allowing KB readers. SQLite releases the lease if a process exits.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        lease_path = self.db_path.with_name(f"{self.db_path.name}.sync-lock.sqlite")
        async with aiosqlite.connect(lease_path, timeout=0) as lease:
            try:
                await lease.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise SyncAlreadyRunningError("A sync is already running.") from exc
                raise
            try:
                await self._init_all_schemas()
                return await self._run_locked(resume=resume, revalidate_all=revalidate_all)
            finally:
                if lease.in_transaction:
                    await lease.rollback()

    async def _run_locked(self, *, resume: bool, revalidate_all: bool) -> SyncOutcome:
        run_id = f"sync-{uuid.uuid4().hex[:10]}"
        started = _now_iso()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT url, status, sitemap_lastmod FROM pages WHERE kind = 'article'"
            ) as cursor:
                known = {str(row["url"]): row for row in await cursor.fetchall()}
            active = sum(row["status"] == "parsed" for row in known.values())
            async with db.execute(
                """
                SELECT 1 FROM crawl_runs WHERE sitemap_url = ?
                  AND status = 'completed' AND target_limit IS NULL AND parsed_count > 0
                LIMIT 1
                """,
                (self.sitemap_url,),
            ) as cursor:
                baseline_ready = await cursor.fetchone() is not None
            async with db.execute(
                """
                SELECT baseline_url_count FROM sync_runs WHERE sitemap_url = ?
                  AND status = 'healthy' AND finished_at IS NOT NULL
                ORDER BY started_at DESC LIMIT 1
                """,
                (self.sitemap_url,),
            ) as cursor:
                prior = await cursor.fetchone()
            baseline = max(active, int(prior[0]) if prior else 0)

        if active < self.min_baseline_articles or not baseline_ready:
            return await self._record_early_outcome(
                run_id,
                started,
                baseline,
                "skipped",
                "Sync skipped by baseline guard: requires at least "
                f"{self.min_baseline_articles} active articles from a completed, unlimited crawl "
                "of this sitemap.",
            )

        # Always recover a run interrupted by shutdown; --resume also retries failures.
        async with (
            aiosqlite.connect(self.db_path) as db,
            db.execute(
                """
                SELECT run_id, baseline_url_count FROM sync_runs sr
                WHERE sitemap_url = ? AND (
                    finished_at IS NULL OR (? AND EXISTS (
                        SELECT 1 FROM sync_items si WHERE si.run_id = sr.run_id
                        AND si.status IN ('pending', 'failed')
                    ))
                )
                ORDER BY (finished_at IS NULL) DESC, started_at DESC LIMIT 1
                """,
                (self.sitemap_url, resume),
            ) as cursor,
        ):
            previous = await cursor.fetchone()
        if previous:
            return await self._execute_sync_items(str(previous[0]), int(previous[1]), resumed=True)

        try:
            response = await self.fetcher.fetch(self.sitemap_url, track_circuit=False)
            entries = self._validated_articles(parse_sitemap_xml(response.text))
        except KillSwitchTriggeredError:
            return await self._record_early_outcome(
                run_id, started, baseline, "failed", "Sync stopped by the crawl kill switch."
            )
        except Exception as exc:
            return await self._record_early_outcome(
                run_id,
                started,
                baseline,
                "suspicious",
                f"Sitemap fetch or validation failed ({_failure_label(exc)}). KB preserved.",
            )

        discovered = len(entries)
        if discovered < baseline * (1.0 - self.shrink_threshold):
            return await self._record_early_outcome(
                run_id,
                started,
                baseline,
                "suspicious",
                f"Sitemap shrank from {baseline} to {discovered} articles. KB preserved.",
                discovered=discovered,
            )

        planned: list[tuple[str, str, str | None]] = []
        for url, entry in entries.items():
            old = known.get(url)
            if old is None or old["status"] != "parsed":
                planned.append((url, "added", entry.lastmod))
            elif (
                revalidate_all
                or len(known) <= self.revalidate_threshold
                or not entry.lastmod
                or entry.lastmod != old["sitemap_lastmod"]
            ):
                planned.append((url, "updated", entry.lastmod))
        planned.extend(
            (url, "removed", None)
            for url, row in known.items()
            if row["status"] == "parsed" and url not in entries
        )
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO sync_runs
                    (run_id, started_at, status, baseline_url_count, sitemap_url, notes)
                VALUES (?, ?, 'healthy', ?, ?, 'In progress')
                """,
                (run_id, started, discovered, self.sitemap_url),
            )
            await db.executemany(
                """
                INSERT INTO sync_items (run_id, url, action, sitemap_lastmod, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(run_id, url, action, lastmod, started) for url, action, lastmod in planned],
            )
            await db.commit()
        return await self._execute_sync_items(run_id, discovered, resumed=False)

    def _validated_articles(self, entries: list[SitemapEntry]) -> dict[str, SitemapEntry]:
        origin = urlsplit(self.sitemap_url)
        articles: dict[str, SitemapEntry] = {}
        for entry in entries:
            url = urlsplit(entry.url)
            if (url.scheme, url.netloc) != (origin.scheme, origin.netloc) or url.fragment:
                raise ValueError("Sitemap contains an invalid or off-origin URL.")
            if entry.kind == "article":
                articles[entry.url] = entry
        if not articles:
            raise ValueError("Sitemap contains no article URLs.")
        return articles

    async def _record_early_outcome(
        self,
        run_id: str,
        started: str,
        baseline: int,
        status: Literal["suspicious", "skipped", "failed"],
        notes: str,
        *,
        discovered: int = 0,
    ) -> SyncOutcome:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO sync_runs
                  (run_id, started_at, finished_at, status, baseline_url_count, sitemap_url, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    started,
                    _now_iso(),
                    status,
                    baseline,
                    self.sitemap_url,
                    notes,
                ),
            )
            await db.commit()
        return SyncOutcome(
            run_id=run_id,
            status=status,
            baseline_url_count=baseline,
            discovered_url_count=discovered,
            notes=notes,
        )

    async def _execute_sync_items(
        self, run_id: str, discovered: int, *, resumed: bool
    ) -> SyncOutcome:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE sync_runs SET finished_at = NULL, notes = 'In progress' WHERE run_id = ?",
                (run_id,),
            )
            await db.commit()
            async with db.execute(
                """
                SELECT url, action, sitemap_lastmod FROM sync_items
                WHERE run_id = ? AND status != 'done' ORDER BY action, url
                """,
                (run_id,),
            ) as cursor:
                items = await cursor.fetchall()

        paused = ""
        for url, action, lastmod in items:
            existing = await self.crawl_db.get_page(url)
            try:
                if action == "removed":
                    await self._recheck_omitted(run_id, url, existing)
                else:
                    await self._prepare_and_swap_article(
                        run_id=run_id,
                        url=url,
                        sitemap_lastmod=lastmod,
                        existing=existing,
                        action="added" if action == "added" else "updated",
                    )
            except (
                KillSwitchTriggeredError,
                CircuitBreakerTrippedError,
                SpendLimitExceededError,
            ) as exc:
                paused = f"Paused ({_failure_label(exc)}). Resume to finish pending items."
                break
            except Exception as exc:
                async with aiosqlite.connect(self.db_path) as db:
                    await db.execute(
                        "UPDATE sync_items SET status = 'failed', error = ?, updated_at = ? "
                        "WHERE run_id = ? AND url = ?",
                        (_failure_label(exc), _now_iso(), run_id, url),
                    )
                    await db.commit()

        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                """
                SELECT added, updated, removed,
                  (SELECT COUNT(*) FROM sync_items WHERE run_id = sr.run_id AND status = 'done'),
                  (SELECT COUNT(*) FROM sync_items WHERE run_id = sr.run_id AND status = 'failed'),
                  (SELECT COALESCE(SUM(flagged_count), 0) FROM sync_items WHERE run_id = sr.run_id)
                FROM sync_runs sr WHERE run_id = ?
                """,
                (run_id,),
            ) as cursor:
                row = await cursor.fetchone()
            assert row is not None
            added, updated, removed, done, failed, flagged = map(int, row)
            unchanged = max(0, done - added - updated - removed)
            status: Literal["healthy", "failed"] = "failed" if failed or paused else "healthy"
            notes = f"{unchanged} unchanged, {failed} failed, {flagged} expert review flags." + (
                f" {paused}" if paused else ""
            )
            await db.execute(
                "UPDATE sync_runs SET finished_at = ?, status = ?, notes = ? WHERE run_id = ?",
                (_now_iso(), status, notes, run_id),
            )
            await db.commit()
        return SyncOutcome(
            run_id=run_id,
            status=status,
            resumed=resumed,
            added=added,
            updated=updated,
            removed=removed,
            unchanged=unchanged,
            failed=failed,
            flagged_expert_tasks=flagged,
            baseline_url_count=discovered,
            discovered_url_count=discovered,
            notes=notes,
        )

    async def _recheck_omitted(self, run_id: str, url: str, existing: PageRecord | None) -> None:
        try:
            await self.fetcher.fetch(url, track_circuit=False)
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code not in (404, 410) or exc.request.url != httpx.URL(url):
                raise
        else:
            async with aiosqlite.connect(self.db_path) as db:
                await self._finish_item(db, run_id, url)
                await db.commit()
            return

        if existing is None or not existing.article_id:
            raise ValueError("Omitted URL has no article record to remove.")

        async def checkpoint(db: aiosqlite.Connection) -> None:
            flagged = await self.expert_store.flag_tasks_for_article_change(
                db,
                article_id=existing.article_id,
                new_hash=None,
                reason=f"Linked source article {existing.article_id} returned HTTP {code}.",
            )
            await self._finish_item(db, run_id, url, "removed", flagged)

        await self.index.atomic_remove_article(
            url=url, article_id=existing.article_id, checkpoint=checkpoint
        )

    @staticmethod
    async def _finish_item(
        db: aiosqlite.Connection,
        run_id: str,
        url: str,
        changed: Literal["added", "updated", "removed"] | None = None,
        flagged: int = 0,
    ) -> None:
        await db.execute(
            """
            UPDATE sync_items SET status = 'done', error = NULL, flagged_count = ?, updated_at = ?
            WHERE run_id = ? AND url = ?
            """,
            (flagged, _now_iso(), run_id, url),
        )
        if changed is not None:
            await db.execute(
                """
                UPDATE sync_runs SET added = added + ?, updated = updated + ?, removed = removed + ?
                WHERE run_id = ?
                """,
                (
                    int(changed == "added"),
                    int(changed == "updated"),
                    int(changed == "removed"),
                    run_id,
                ),
            )
