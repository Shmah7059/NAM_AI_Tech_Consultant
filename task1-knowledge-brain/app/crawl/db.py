from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import aiosqlite
from pydantic import BaseModel, Field

PageStatus = Literal["discovered", "fetched", "parsed", "failed", "removed"]
PageKind = Literal["article", "folder", "category", "other"]

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS pages (
    url TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    folder TEXT NOT NULL DEFAULT '',
    article_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK(status IN ('discovered', 'fetched', 'parsed', 'failed', 'removed')),
    etag TEXT,
    last_modified TEXT,
    sitemap_lastmod TEXT,
    content_hash TEXT,
    raw_html TEXT,
    markdown TEXT,
    breadcrumbs_json TEXT NOT NULL DEFAULT '[]',
    updated_at_source TEXT,
    fetched_at TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    last_run_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_pages_status ON pages(status);
CREATE INDEX IF NOT EXISTS idx_pages_kind ON pages(kind);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id TEXT NOT NULL,
    page_url TEXT NOT NULL,
    image_url TEXT NOT NULL,
    sha256 TEXT NOT NULL DEFAULT '',
    file_path TEXT NOT NULL DEFAULT '',
    nearest_heading TEXT NOT NULL DEFAULT '',
    paragraph_index INTEGER NOT NULL DEFAULT 0,
    alt_text TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK(status IN ('saved', 'skipped', 'failed')),
    error TEXT,
    fetched_at TEXT NOT NULL,
    UNIQUE(article_id, image_url)
);
CREATE INDEX IF NOT EXISTS idx_images_article_id ON images(article_id);
CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images(sha256);

CREATE TABLE IF NOT EXISTS crawl_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    target_limit INTEGER,
    sitemap_url TEXT NOT NULL,
    discovered_count INTEGER NOT NULL DEFAULT 0,
    fetched_count INTEGER NOT NULL DEFAULT 0,
    parsed_count INTEGER NOT NULL DEFAULT 0,
    skipped_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    images_saved INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS crawl_run_items (
    run_id TEXT NOT NULL,
    ord INTEGER NOT NULL,
    url TEXT NOT NULL,
    PRIMARY KEY (run_id, url)
);
CREATE INDEX IF NOT EXISTS idx_crawl_run_items_ord ON crawl_run_items(run_id, ord);
"""


def _now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class PageRecord(BaseModel):
    """Typed projection of a row in the `pages` table."""

    url: str
    kind: PageKind
    category: str = ""
    folder: str = ""
    article_id: str = ""
    title: str = ""
    status: PageStatus
    etag: str | None = None
    last_modified: str | None = None
    sitemap_lastmod: str | None = None
    content_hash: str | None = None
    raw_html: str | None = None
    markdown: str | None = None
    breadcrumbs: list[str] = Field(default_factory=list)
    updated_at_source: str | None = None
    fetched_at: str | None = None
    attempts: int = 0
    error: str | None = None
    last_run_id: str | None = None


class CrawlRunRecord(BaseModel):
    """Typed projection of a row in `crawl_runs`."""

    run_id: str
    started_at: str
    finished_at: str | None = None
    status: str
    target_limit: int | None = None
    sitemap_url: str
    discovered_count: int = 0
    fetched_count: int = 0
    parsed_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    images_saved: int = 0
    notes: str = ""


class ImageRecord(BaseModel):
    """Typed image capture metadata linked to an article and document position."""

    article_id: str
    page_url: str
    image_url: str
    sha256: str = ""
    file_path: str = ""
    nearest_heading: str = ""
    paragraph_index: int = 0
    alt_text: str = ""
    width: int = 0
    height: int = 0
    status: Literal["saved", "skipped", "failed"]
    error: str | None = None


class CrawlStatusSummary(BaseModel):
    """Aggregated counts surfaced by `kb status`."""

    page_counts: dict[str, int]
    kind_counts: dict[str, int]
    images_saved: int
    images_unique_sha: int
    images_failed: int
    latest_run: CrawlRunRecord | None
    recent_runs: list[CrawlRunRecord]


class CrawlDatabase:
    """Async SQLite repository persisting crawl state after every single page."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    async def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(_DDL)
            await db.commit()

    async def create_run(
        self,
        *,
        run_id: str,
        sitemap_url: str,
        target_limit: int | None,
        urls: list[tuple[str, PageKind, str | None]],
    ) -> CrawlRunRecord:
        await self.init_schema()
        started_at = _now_iso()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO crawl_runs (
                    run_id, started_at, status, target_limit, sitemap_url, discovered_count
                ) VALUES (?, ?, 'running', ?, ?, ?)
                """,
                (run_id, started_at, target_limit, sitemap_url, len(urls)),
            )
            for idx, (url, kind, lastmod) in enumerate(urls):
                await db.execute(
                    """
                    INSERT INTO pages (url, kind, status, sitemap_lastmod, last_run_id)
                    VALUES (?, ?, 'discovered', ?, ?)
                    ON CONFLICT(url) DO UPDATE SET
                        kind = excluded.kind,
                        sitemap_lastmod = COALESCE(excluded.sitemap_lastmod, pages.sitemap_lastmod),
                        last_run_id = excluded.last_run_id
                    """,
                    (url, kind, lastmod, run_id),
                )
                await db.execute(
                    """
                    INSERT OR REPLACE INTO crawl_run_items (run_id, ord, url)
                    VALUES (?, ?, ?)
                    """,
                    (run_id, idx, url),
                )
            await db.commit()
        return CrawlRunRecord(
            run_id=run_id,
            started_at=started_at,
            status="running",
            target_limit=target_limit,
            sitemap_url=sitemap_url,
            discovered_count=len(urls),
        )

    async def get_latest_resumable_run(self) -> CrawlRunRecord | None:
        if not self.db_path.exists():
            return None
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT * FROM crawl_runs
                WHERE status IN (
                    'running', 'paused_circuit_breaker', 'paused_kill_switch', 'failed'
                )
                ORDER BY started_at DESC
                LIMIT 1
                """
            ) as cursor:
                row = await cursor.fetchone()
                return self._row_to_run(row) if row is not None else None

    async def mark_run_resumed(self, run_id: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE crawl_runs SET status = 'running', finished_at = NULL WHERE run_id = ?",
                (run_id,),
            )
            await db.commit()

    async def get_run_pending_pages(self, run_id: str) -> list[PageRecord]:
        """Return ordered pages queued in `run_id` that are NOT already `parsed`."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT p.* FROM crawl_run_items i
                JOIN pages p ON p.url = i.url
                WHERE i.run_id = ?
                  AND p.status NOT IN ('parsed', 'removed')
                ORDER BY i.ord ASC
                """,
                (run_id,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_page(r) for r in rows]

    async def get_run_all_pages(self, run_id: str) -> list[PageRecord]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT p.* FROM crawl_run_items i
                JOIN pages p ON p.url = i.url
                WHERE i.run_id = ?
                ORDER BY i.ord ASC
                """,
                (run_id,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_page(r) for r in rows]

    async def get_page(self, url: str) -> PageRecord | None:
        if not self.db_path.exists():
            return None
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM pages WHERE url = ?", (url,)) as cursor:
                row = await cursor.fetchone()
                return self._row_to_page(row) if row is not None else None

    async def mark_page_fetched(
        self,
        *,
        url: str,
        raw_html: str,
        content_hash: str,
        etag: str | None,
        last_modified: str | None,
        run_id: str,
    ) -> None:
        """Persist raw fetched state immediately before parsing."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE pages
                SET status = 'fetched',
                    raw_html = ?,
                    content_hash = ?,
                    etag = COALESCE(?, etag),
                    last_modified = COALESCE(?, last_modified),
                    fetched_at = ?,
                    attempts = attempts + 1,
                    error = NULL,
                    last_run_id = ?
                WHERE url = ?
                """,
                (raw_html, content_hash, etag, last_modified, _now_iso(), run_id, url),
            )
            await db.commit()

    async def mark_page_not_modified(self, *, url: str, run_id: str) -> None:
        """Record conditional GET 304 without discarding previously parsed content."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE pages
                SET status = CASE
                        WHEN markdown IS NOT NULL AND markdown != '' THEN 'parsed'
                        ELSE status
                    END,
                    fetched_at = ?,
                    attempts = attempts + 1,
                    error = NULL,
                    last_run_id = ?
                WHERE url = ?
                """,
                (_now_iso(), run_id, url),
            )
            await db.commit()

    async def mark_page_parsed(
        self,
        *,
        url: str,
        article_id: str,
        title: str,
        category: str,
        folder: str,
        markdown: str,
        breadcrumbs: list[str],
        updated_at_source: str | None,
        run_id: str,
    ) -> None:
        """Persist parsed article state atomically after page parsing."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE pages
                SET status = 'parsed',
                    article_id = ?,
                    title = ?,
                    category = ?,
                    folder = ?,
                    markdown = ?,
                    breadcrumbs_json = ?,
                    updated_at_source = COALESCE(?, sitemap_lastmod),
                    error = NULL,
                    last_run_id = ?
                WHERE url = ?
                """,
                (
                    article_id,
                    title,
                    category,
                    folder,
                    markdown,
                    json.dumps(breadcrumbs),
                    updated_at_source,
                    run_id,
                    url,
                ),
            )
            await db.commit()

    async def mark_page_failed(
        self,
        *,
        url: str,
        error: str,
        run_id: str,
        increment_attempts: bool = True,
    ) -> None:
        """Persist page fetch/parse failure immediately so resume knows state."""
        inc = 1 if increment_attempts else 0
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE pages
                SET status = 'failed',
                    attempts = attempts + ?,
                    error = ?,
                    fetched_at = ?,
                    last_run_id = ?
                WHERE url = ?
                """,
                (inc, error[:1000], _now_iso(), run_id, url),
            )
            await db.commit()

    async def upsert_image(self, image: ImageRecord) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await self.write_image(db, image)
            await db.commit()

    @staticmethod
    async def write_image(db: aiosqlite.Connection, image: ImageRecord) -> None:
        await db.execute(
            """
            INSERT INTO images (
                article_id, page_url, image_url, sha256, file_path,
                nearest_heading, paragraph_index, alt_text, width, height,
                status, error, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(article_id, image_url) DO UPDATE SET
                sha256 = excluded.sha256,
                file_path = excluded.file_path,
                nearest_heading = excluded.nearest_heading,
                paragraph_index = excluded.paragraph_index,
                alt_text = excluded.alt_text,
                width = excluded.width,
                height = excluded.height,
                status = excluded.status,
                error = excluded.error,
                fetched_at = excluded.fetched_at
            """,
            (
                image.article_id,
                image.page_url,
                image.image_url,
                image.sha256,
                image.file_path,
                image.nearest_heading,
                image.paragraph_index,
                image.alt_text,
                image.width,
                image.height,
                image.status,
                image.error,
                _now_iso(),
            ),
        )

    async def finish_run(
        self,
        *,
        run_id: str,
        status: str,
        fetched_count: int,
        parsed_count: int,
        skipped_count: int,
        failed_count: int,
        images_saved: int,
        notes: str = "",
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE crawl_runs
                SET finished_at = ?,
                    status = ?,
                    fetched_count = ?,
                    parsed_count = ?,
                    skipped_count = ?,
                    failed_count = ?,
                    images_saved = ?,
                    notes = ?
                WHERE run_id = ?
                """,
                (
                    _now_iso(),
                    status,
                    fetched_count,
                    parsed_count,
                    skipped_count,
                    failed_count,
                    images_saved,
                    notes,
                    run_id,
                ),
            )
            await db.commit()

    async def get_status_summary(self) -> CrawlStatusSummary:
        if not self.db_path.exists():
            return CrawlStatusSummary(
                page_counts={},
                kind_counts={},
                images_saved=0,
                images_unique_sha=0,
                images_failed=0,
                latest_run=None,
                recent_runs=[],
            )
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            page_counts: dict[str, int] = {}
            async with db.execute(
                "SELECT status, COUNT(*) AS cnt FROM pages GROUP BY status"
            ) as cursor:
                for row in await cursor.fetchall():
                    page_counts[str(row["status"])] = int(row["cnt"])

            kind_counts: dict[str, int] = {}
            async with db.execute(
                "SELECT kind, COUNT(*) AS cnt FROM pages GROUP BY kind"
            ) as cursor:
                for row in await cursor.fetchall():
                    kind_counts[str(row["kind"])] = int(row["cnt"])

            async with db.execute(
                """
                SELECT
                    SUM(CASE WHEN status = 'saved' THEN 1 ELSE 0 END) AS saved_cnt,
                    COUNT(DISTINCT CASE
                        WHEN status = 'saved' AND sha256 != '' THEN sha256
                    END) AS unique_sha,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_cnt
                FROM images
                """
            ) as cursor:
                img_row = await cursor.fetchone()
                images_saved = int(img_row["saved_cnt"] or 0) if img_row else 0
                images_unique = int(img_row["unique_sha"] or 0) if img_row else 0
                images_failed = int(img_row["failed_cnt"] or 0) if img_row else 0

            recent_runs: list[CrawlRunRecord] = []
            async with db.execute(
                "SELECT * FROM crawl_runs ORDER BY started_at DESC LIMIT 10"
            ) as cursor:
                for row in await cursor.fetchall():
                    recent_runs.append(self._row_to_run(row))

        return CrawlStatusSummary(
            page_counts=page_counts,
            kind_counts=kind_counts,
            images_saved=images_saved,
            images_unique_sha=images_unique,
            images_failed=images_failed,
            latest_run=recent_runs[0] if recent_runs else None,
            recent_runs=recent_runs,
        )

    @staticmethod
    def _row_to_page(row: aiosqlite.Row) -> PageRecord:
        raw_bc = str(row["breadcrumbs_json"] or "[]")
        breadcrumbs = [str(item) for item in json.loads(raw_bc)]
        kind_raw = str(row["kind"])
        kind: PageKind = "other"
        if kind_raw == "article":
            kind = "article"
        elif kind_raw == "folder":
            kind = "folder"
        elif kind_raw == "category":
            kind = "category"

        status_raw = str(row["status"])
        status: PageStatus = "discovered"
        if status_raw == "fetched":
            status = "fetched"
        elif status_raw == "parsed":
            status = "parsed"
        elif status_raw == "failed":
            status = "failed"
        elif status_raw == "removed":
            status = "removed"
        return PageRecord(
            url=str(row["url"]),
            kind=kind,
            category=str(row["category"] or ""),
            folder=str(row["folder"] or ""),
            article_id=str(row["article_id"] or ""),
            title=str(row["title"] or ""),
            status=status,
            etag=str(row["etag"]) if row["etag"] is not None else None,
            last_modified=str(row["last_modified"]) if row["last_modified"] is not None else None,
            sitemap_lastmod=(
                str(row["sitemap_lastmod"]) if row["sitemap_lastmod"] is not None else None
            ),
            content_hash=str(row["content_hash"]) if row["content_hash"] is not None else None,
            raw_html=str(row["raw_html"]) if row["raw_html"] is not None else None,
            markdown=str(row["markdown"]) if row["markdown"] is not None else None,
            breadcrumbs=breadcrumbs,
            updated_at_source=(
                str(row["updated_at_source"]) if row["updated_at_source"] is not None else None
            ),
            fetched_at=str(row["fetched_at"]) if row["fetched_at"] is not None else None,
            attempts=int(row["attempts"] or 0),
            error=str(row["error"]) if row["error"] is not None else None,
            last_run_id=str(row["last_run_id"]) if row["last_run_id"] is not None else None,
        )

    @staticmethod
    def _row_to_run(row: aiosqlite.Row) -> CrawlRunRecord:
        return CrawlRunRecord(
            run_id=str(row["run_id"]),
            started_at=str(row["started_at"]),
            finished_at=str(row["finished_at"]) if row["finished_at"] is not None else None,
            status=str(row["status"]),
            target_limit=int(row["target_limit"]) if row["target_limit"] is not None else None,
            sitemap_url=str(row["sitemap_url"]),
            discovered_count=int(row["discovered_count"] or 0),
            fetched_count=int(row["fetched_count"] or 0),
            parsed_count=int(row["parsed_count"] or 0),
            skipped_count=int(row["skipped_count"] or 0),
            failed_count=int(row["failed_count"] or 0),
            images_saved=int(row["images_saved"] or 0),
            notes=str(row["notes"] or ""),
        )
