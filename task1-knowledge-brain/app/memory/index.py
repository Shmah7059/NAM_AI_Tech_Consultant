from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import aiosqlite
import numpy as np
from pydantic import BaseModel, Field

from app.crawl.db import CrawlDatabase, ImageRecord
from app.memory.chunker import ChunkRecord, ImageChunkInput, chunk_article
from app.memory.embeddings import EmbeddingProvider
from app.memory.vision import (
    CachedCaptionResult,
    CaptionTaskInput,
    ImageCaptionOutput,
    VisionCaptioner,
    compute_caption_cost_per_100_images,
)

RetrievalMode = Literal["hybrid", "dense", "keyword"]

_INDEX_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    article_id TEXT NOT NULL,
    page_url TEXT NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    folder TEXT NOT NULL DEFAULT '',
    chunk_type TEXT NOT NULL CHECK(chunk_type IN ('text', 'image', 'expert')),
    heading_path TEXT NOT NULL DEFAULT '',
    snippet TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    image_ids_json TEXT NOT NULL DEFAULT '[]',
    image_url TEXT,
    position TEXT NOT NULL DEFAULT '',
    article_hash TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK(status IN ('active', 'removed')) DEFAULT 'active',
    embedding_model TEXT NOT NULL,
    embedding_blob BLOB NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_article_id ON chunks(article_id);
CREATE INDEX IF NOT EXISTS idx_chunks_status ON chunks(status);
CREATE INDEX IF NOT EXISTS idx_chunks_filters ON chunks(status, category, folder, chunk_type);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    category,
    folder,
    text
);
"""

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_STOP_TOKENS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "how",
        "what",
        "where",
        "when",
        "which",
        "does",
        "can",
        "you",
        "your",
        "are",
        "from",
        "this",
        "that",
        "into",
    }
)


def _build_fts_query(query: str) -> str:
    """Build a safe OR-joined FTS5 MATCH query immune to FTS5 syntax punctuation."""
    raw_tokens = _FTS_TOKEN_RE.findall(query.lower())
    filtered = [t for t in raw_tokens if t not in _STOP_TOKENS]
    tokens = filtered or raw_tokens
    if not tokens:
        return ""
    deduped = list(dict.fromkeys(tokens))[:16]
    return " OR ".join(f'"{tok}"' for tok in deduped)


class SearchFilterSpec(BaseModel):
    """Metadata filters applied to active chunks."""

    category: str | None = None
    folder: str | None = None
    chunk_type: Literal["text", "image", "expert"] | None = None


class SearchHit(BaseModel):
    """Single ranked retrieval hit aligned with contract SearchPassage."""

    chunk_id: str
    article_id: str
    title: str
    url: str
    category: str
    folder: str
    chunk_type: Literal["text", "image", "expert"]
    score: float
    snippet: str
    text: str
    image_ids: list[str] = Field(default_factory=list)
    image_url: str | None = None
    article_hash: str | None = None


class ImageMetadataRecord(BaseModel):
    """Joined active image + caption metadata returned for UI thumbnails and citations."""

    image_id: str
    article_id: str
    image_url: str
    file_path: str
    alt_text: str
    caption: str
    position: str


class AtomicPageSwapSpec(BaseModel):
    """Validated page fields committed atomically alongside prepared chunks & vectors."""

    url: str
    kind: Literal["article", "folder", "category", "other"] = "article"
    article_id: str
    title: str
    category: str
    folder: str
    markdown: str
    breadcrumbs: list[str]
    content_hash: str
    raw_html: str
    etag: str | None = None
    last_modified: str | None = None
    sitemap_lastmod: str | None = None
    updated_at_source: str | None = None
    fetched_at: str
    run_id: str


class IndexRunSummary(BaseModel):
    """Counts and captioning cost summary produced by MemoryIndexer."""

    articles_indexed: int
    articles_skipped_removed: int
    text_chunks: int
    image_chunks: int
    images_captioned_new: int
    images_cache_hits: int
    images_skipped_decorative: int
    caption_cost_inr: float
    cost_per_100_images_inr: float


def _pack_vector(vec: list[float]) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _unpack_vector(blob: bytes) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    return np.frombuffer(blob, dtype=np.float32)


class MemoryIndex:
    """Embedded SQLite vector + FTS5 keyword index combined via Reciprocal Rank Fusion."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    async def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(_INDEX_DDL)
            await db.commit()

    async def clear_chunks(self) -> None:
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM chunks")
            await db.execute("DELETE FROM chunks_fts")
            await db.commit()

    async def _insert_chunk_row(
        self,
        db: aiosqlite.Connection,
        *,
        chunk: ChunkRecord,
        embedding_model: str,
        vector: list[float],
        now: str,
    ) -> None:
        await db.execute(
            """
            INSERT INTO chunks (
                chunk_id, article_id, page_url, title, category, folder,
                chunk_type, heading_path, snippet, text, token_count,
                image_ids_json, image_url, position, article_hash, status,
                embedding_model, embedding_blob, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk.chunk_id,
                chunk.article_id,
                chunk.page_url,
                chunk.title,
                chunk.category,
                chunk.folder,
                chunk.chunk_type,
                chunk.heading_path,
                chunk.snippet,
                chunk.text,
                chunk.token_count,
                json.dumps(chunk.image_ids),
                chunk.image_url,
                chunk.position,
                chunk.article_hash,
                chunk.status,
                embedding_model,
                _pack_vector(vector),
                now,
            ),
        )
        if chunk.status == "active":
            await db.execute(
                """
                INSERT INTO chunks_fts (chunk_id, title, category, folder, text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    chunk.chunk_id,
                    chunk.title,
                    chunk.category,
                    chunk.folder,
                    chunk.text,
                ),
            )

    async def upsert_article_chunks(
        self,
        *,
        article_id: str,
        chunks: list[ChunkRecord],
        embedding_model: str,
        vectors: list[list[float]],
    ) -> None:
        """Atomically replace all chunks and FTS5 entries for a single article."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have identical length")
        await self.init_schema()
        now = datetime.now(tz=UTC).isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN")
            try:
                await db.execute(
                    "DELETE FROM chunks_fts WHERE chunk_id IN "
                    "(SELECT chunk_id FROM chunks WHERE article_id = ?)",
                    (article_id,),
                )
                await db.execute("DELETE FROM chunks WHERE article_id = ?", (article_id,))

                for chunk, vec in zip(chunks, vectors, strict=True):
                    await self._insert_chunk_row(
                        db,
                        chunk=chunk,
                        embedding_model=embedding_model,
                        vector=vec,
                        now=now,
                    )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

    async def upsert_expert_chunk(
        self,
        *,
        chunk: ChunkRecord,
        embedding_model: str,
        vector: list[float],
    ) -> None:
        """Atomically insert or update a single published expert chunk."""
        await self.init_schema()
        now = datetime.now(tz=UTC).isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN")
            try:
                await db.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk.chunk_id,))
                await db.execute("DELETE FROM chunks WHERE chunk_id = ?", (chunk.chunk_id,))
                await self._insert_chunk_row(
                    db,
                    chunk=chunk,
                    embedding_model=embedding_model,
                    vector=vector,
                    now=now,
                )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

    async def get_active_chunk_ids(self, chunk_ids: list[str]) -> set[str]:
        """Return subset of `chunk_ids` that currently exist with status='active'."""
        cleaned = [cid for cid in dict.fromkeys(chunk_ids) if cid]
        if not cleaned or not self.db_path.exists():
            return set()
        await self.init_schema()
        placeholders = ", ".join("?" for _ in cleaned)
        async with aiosqlite.connect(self.db_path) as db:
            sql = (
                f"SELECT chunk_id FROM chunks WHERE status = 'active' "
                f"AND chunk_id IN ({placeholders})"
            )
            async with db.execute(sql, tuple(cleaned)) as cursor:
                return {str(row[0]) for row in await cursor.fetchall()}

    async def get_images_metadata(self, image_ids: list[str]) -> dict[str, ImageMetadataRecord]:
        """Look up saved non-removed images and their latest captions keyed by image SHA-256."""
        cleaned = [iid for iid in dict.fromkeys(image_ids) if iid]
        if not cleaned or not self.db_path.exists():
            return {}
        await CrawlDatabase(self.db_path).init_schema()
        await self.init_schema()
        placeholders = ", ".join("?" for _ in cleaned)
        out: dict[str, ImageMetadataRecord] = {}
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            # Left join pages & captions cleanly even before caption cache table exists.
            async with db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='image_captions'"
            ) as tbl_cur:
                has_captions_tbl = (await tbl_cur.fetchone()) is not None

            if has_captions_tbl:
                sql = f"""
                    SELECT
                        i.sha256,
                        i.article_id,
                        i.image_url,
                        i.file_path,
                        i.nearest_heading,
                        i.paragraph_index,
                        i.alt_text,
                        COALESCE(ic.caption_json, '') AS caption_json,
                        COALESCE(ic.is_decorative, 0) AS is_decorative
                    FROM images i
                    LEFT JOIN pages p ON p.url = i.page_url
                    LEFT JOIN image_captions ic ON ic.sha256 = i.sha256
                    WHERE i.status = 'saved'
                      AND COALESCE(p.status, 'parsed') != 'removed'
                      AND i.sha256 IN ({placeholders})
                    ORDER BY i.id ASC
                """
            else:
                sql = f"""
                    SELECT
                        i.sha256,
                        i.article_id,
                        i.image_url,
                        i.file_path,
                        i.nearest_heading,
                        i.paragraph_index,
                        i.alt_text,
                        '' AS caption_json,
                        0 AS is_decorative
                    FROM images i
                    LEFT JOIN pages p ON p.url = i.page_url
                    WHERE i.status = 'saved'
                      AND COALESCE(p.status, 'parsed') != 'removed'
                      AND i.sha256 IN ({placeholders})
                    ORDER BY i.id ASC
                """
            async with db.execute(sql, tuple(cleaned)) as cursor:
                for row in await cursor.fetchall():
                    sha = str(row["sha256"])
                    if sha in out or int(row["is_decorative"] or 0) == 1:
                        continue
                    cap_summary = str(row["alt_text"] or "Help-center screenshot")
                    raw_cap = str(row["caption_json"] or "")
                    if raw_cap:
                        try:
                            cap_obj = ImageCaptionOutput.model_validate_json(raw_cap)
                            cap_summary = cap_obj.what_it_shows
                            if cap_obj.ui_elements_and_labels:
                                cap_summary += (
                                    f" (UI: {', '.join(cap_obj.ui_elements_and_labels[:4])})"
                                )
                        except Exception:
                            pass
                    heading = str(row["nearest_heading"] or "").strip()
                    p_idx = int(row["paragraph_index"] or 0)
                    position = f"{heading} > paragraph {p_idx}" if heading else f"paragraph {p_idx}"
                    out[sha] = ImageMetadataRecord(
                        image_id=sha,
                        article_id=str(row["article_id"]),
                        image_url=str(row["image_url"]),
                        file_path=str(row["file_path"]),
                        alt_text=str(row["alt_text"] or "Screenshot"),
                        caption=cap_summary,
                        position=position,
                    )
        return out

    async def set_article_status(
        self, article_id: str, status: Literal["active", "removed"]
    ) -> None:
        """Mark article chunks active/removed, delete removed vectors, and purge FTS5."""
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN")
            try:
                if status == "removed":
                    await self._remove_article_chunks(db, article_id)
                else:
                    await db.execute(
                        "UPDATE chunks SET status = ? WHERE article_id = ?",
                        (status, article_id),
                    )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

    @staticmethod
    async def _remove_article_chunks(db: aiosqlite.Connection, article_id: str) -> None:
        await db.execute(
            "DELETE FROM chunks_fts WHERE chunk_id IN "
            "(SELECT chunk_id FROM chunks WHERE article_id = ?)",
            (article_id,),
        )
        await db.execute(
            "UPDATE chunks SET status = 'removed', embedding_blob = X'', updated_at = ? "
            "WHERE article_id = ?",
            (datetime.now(tz=UTC).isoformat(), article_id),
        )

    async def atomic_remove_article(
        self,
        *,
        url: str,
        article_id: str,
        checkpoint: Callable[[aiosqlite.Connection], Awaitable[None]],
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            await db.execute(
                "UPDATE pages SET status = 'removed', error = NULL WHERE url = ?", (url,)
            )
            await self._remove_article_chunks(db, article_id)
            await checkpoint(db)
            await db.commit()

    async def atomic_swap_page_and_chunks(
        self,
        *,
        page: AtomicPageSwapSpec,
        chunks: list[ChunkRecord],
        embedding_model: str,
        vectors: list[list[float]],
        images: list[ImageRecord],
        checkpoint: Callable[[aiosqlite.Connection], Awaitable[None]],
    ) -> None:
        """Swap parsed page row, old chunks/vectors, and replacement chunks in ONE transaction."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have identical length")
        now = datetime.now(tz=UTC).isoformat()

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                await db.execute(
                    """
                    INSERT INTO pages (
                        url, kind, category, folder, article_id, title, status,
                        etag, last_modified, sitemap_lastmod, content_hash, raw_html,
                        markdown, breadcrumbs_json, updated_at_source, fetched_at,
                        attempts, error, last_run_id
                    ) VALUES (?, ?, ?, ?, ?, ?, 'parsed', ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, NULL, ?)
                    ON CONFLICT(url) DO UPDATE SET
                        kind = excluded.kind,
                        category = excluded.category,
                        folder = excluded.folder,
                        article_id = excluded.article_id,
                        title = excluded.title,
                        status = 'parsed',
                        etag = excluded.etag,
                        last_modified = excluded.last_modified,
                        sitemap_lastmod = COALESCE(excluded.sitemap_lastmod, pages.sitemap_lastmod),
                        content_hash = excluded.content_hash,
                        raw_html = excluded.raw_html,
                        markdown = excluded.markdown,
                        breadcrumbs_json = excluded.breadcrumbs_json,
                        updated_at_source = COALESCE(
                            excluded.updated_at_source, excluded.sitemap_lastmod
                        ),
                        fetched_at = excluded.fetched_at,
                        attempts = pages.attempts + 1,
                        error = NULL,
                        last_run_id = excluded.last_run_id
                    """,
                    (
                        page.url,
                        page.kind,
                        page.category,
                        page.folder,
                        page.article_id,
                        page.title,
                        page.etag,
                        page.last_modified,
                        page.sitemap_lastmod,
                        page.content_hash,
                        page.raw_html,
                        page.markdown,
                        json.dumps(page.breadcrumbs),
                        page.updated_at_source,
                        page.fetched_at,
                        page.run_id,
                    ),
                )
                await db.execute(
                    "DELETE FROM chunks_fts WHERE chunk_id IN "
                    "(SELECT chunk_id FROM chunks WHERE article_id = ?)",
                    (page.article_id,),
                )
                await db.execute("DELETE FROM chunks WHERE article_id = ?", (page.article_id,))

                for chunk, vec in zip(chunks, vectors, strict=True):
                    await self._insert_chunk_row(
                        db,
                        chunk=chunk,
                        embedding_model=embedding_model,
                        vector=vec,
                        now=now,
                    )
                await db.execute("DELETE FROM images WHERE page_url = ?", (page.url,))
                for image in images:
                    await CrawlDatabase.write_image(db, image)
                await checkpoint(db)
                await db.commit()
            except Exception:
                await db.rollback()
                raise

    async def get_latest_snapshot_at(self) -> str:
        if not self.db_path.exists():
            return datetime.now(tz=UTC).isoformat()
        await self.init_schema()
        async with (
            aiosqlite.connect(self.db_path) as db,
            db.execute("SELECT MAX(updated_at) FROM chunks") as cursor,
        ):
            row = await cursor.fetchone()
            if row and row[0]:
                return str(row[0])
        return datetime.now(tz=UTC).isoformat()

    async def count_chunks(self, *, status: str | None = "active") -> int:
        if not self.db_path.exists():
            return 0
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            if status is None:
                query = "SELECT COUNT(*) FROM chunks"
                params: tuple[str, ...] = ()
            else:
                query = "SELECT COUNT(*) FROM chunks WHERE status = ?"
                params = (status,)
            async with db.execute(query, params) as cursor:
                row = await cursor.fetchone()
                return int(row[0]) if row else 0

    async def search(
        self,
        *,
        query: str,
        query_vector: list[float] | None,
        top_k: int = 5,
        filters: SearchFilterSpec | None = None,
        mode: RetrievalMode = "hybrid",
        rrf_k: int = 60,
        embedding_model: str | None = None,
    ) -> list[SearchHit]:
        """Search active chunks using dense, keyword (FTS5), or RRF hybrid ranking."""
        if not self.db_path.exists():
            return []
        await self.init_schema()

        where_clauses = ["c.status = 'active'"]
        params: list[str] = []
        if filters is not None:
            if filters.category:
                where_clauses.append("LOWER(c.category) = LOWER(?)")
                params.append(filters.category)
            if filters.folder:
                where_clauses.append("LOWER(c.folder) = LOWER(?)")
                params.append(filters.folder)
            if filters.chunk_type:
                where_clauses.append("c.chunk_type = ?")
                params.append(filters.chunk_type)

        where_sql = " AND ".join(where_clauses)
        candidate_limit = max(top_k * 6, 30)

        dense_ranked: list[tuple[str, float]] = []
        keyword_ranked: list[tuple[str, float]] = []
        chunk_rows: dict[str, aiosqlite.Row] = {}

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            if mode in ("hybrid", "dense") and query_vector is not None:
                q_vec = np.asarray(query_vector, dtype=np.float32)
                dense_sql = f"SELECT c.* FROM chunks c WHERE {where_sql}"
                dense_params = list(params)
                if embedding_model:
                    dense_sql += " AND c.embedding_model = ?"
                    dense_params.append(embedding_model)
                async with db.execute(dense_sql, tuple(dense_params)) as cursor:
                    rows = await cursor.fetchall()
                scored_dense: list[tuple[str, float]] = []
                for row in rows:
                    cid = str(row["chunk_id"])
                    chunk_rows[cid] = row
                    vec = _unpack_vector(bytes(row["embedding_blob"]))
                    if vec.shape == q_vec.shape:
                        sim = float(np.dot(q_vec, vec))
                        scored_dense.append((cid, sim))
                scored_dense.sort(key=lambda item: item[1], reverse=True)
                dense_ranked = scored_dense[:candidate_limit]

            if mode in ("hybrid", "keyword"):
                fts_q = _build_fts_query(query)
                if fts_q:
                    kw_sql = f"""
                        SELECT c.*, -bm25(chunks_fts) AS kw_score
                        FROM chunks_fts
                        JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                        WHERE chunks_fts MATCH ? AND {where_sql}
                        ORDER BY kw_score DESC
                        LIMIT ?
                    """
                    kw_params: list[object] = [fts_q, *params, candidate_limit]
                    async with db.execute(kw_sql, tuple(kw_params)) as cursor:
                        for row in await cursor.fetchall():
                            cid = str(row["chunk_id"])
                            chunk_rows[cid] = row
                            keyword_ranked.append((cid, float(row["kw_score"])))

        if mode == "dense":
            final_pairs = dense_ranked[:top_k]
        elif mode == "keyword":
            final_pairs = keyword_ranked[:top_k]
        else:
            rrf_scores: dict[str, float] = {}
            for rank_idx, (cid, _) in enumerate(dense_ranked, start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank_idx))
            for rank_idx, (cid, _) in enumerate(keyword_ranked, start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank_idx))
            final_pairs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        hits: list[SearchHit] = []
        for cid, score in final_pairs:
            hit_row = chunk_rows.get(cid)
            if hit_row is None:
                continue
            chunk_type_raw = str(hit_row["chunk_type"])
            chunk_type: Literal["text", "image", "expert"] = (
                "image"
                if chunk_type_raw == "image"
                else ("expert" if chunk_type_raw == "expert" else "text")
            )
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    article_id=str(hit_row["article_id"]),
                    title=str(hit_row["title"]),
                    url=str(hit_row["page_url"]),
                    category=str(hit_row["category"]),
                    folder=str(hit_row["folder"]),
                    chunk_type=chunk_type,
                    score=round(float(score), 6),
                    snippet=str(hit_row["snippet"]),
                    text=str(hit_row["text"]),
                    image_ids=[str(x) for x in json.loads(str(hit_row["image_ids_json"] or "[]"))],
                    image_url=(
                        str(hit_row["image_url"]) if hit_row["image_url"] is not None else None
                    ),
                    article_hash=str(hit_row["article_hash"]),
                )
            )
        return hits


def _extract_paragraph_context(markdown: str, nearest_heading: str) -> str:
    if nearest_heading and nearest_heading in markdown:
        idx = markdown.find(nearest_heading)
        return markdown[idx : idx + 600]
    return markdown[:600]


class MemoryIndexer:
    """Indexes parsed crawl pages + saved images through VisionCaptioner and MemoryIndex."""

    def __init__(
        self,
        *,
        db_path: Path,
        embedder: EmbeddingProvider,
        captioner: VisionCaptioner | None = None,
    ) -> None:
        self.db_path = db_path
        self.crawl_db = CrawlDatabase(db_path)
        self.index = MemoryIndex(db_path)
        self.embedder = embedder
        self.captioner = captioner

    async def index_all(
        self,
        *,
        run_id: str,
        include_captions: bool = True,
        prompt_version: str | None = None,
    ) -> IndexRunSummary:
        """Index all parsed pages and deactivate removed pages cleanly."""
        await self.crawl_db.init_schema()
        await self.index.init_schema()

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM pages WHERE kind = 'article' OR status = 'removed' ORDER BY url ASC"
            ) as cursor:
                page_rows = await cursor.fetchall()

            async with db.execute(
                "SELECT * FROM images WHERE status = 'saved' ORDER BY id ASC"
            ) as cursor:
                image_rows = await cursor.fetchall()

        images_by_url: dict[str, list[aiosqlite.Row]] = {}
        for im in image_rows:
            images_by_url.setdefault(str(im["page_url"]), []).append(im)

        # 1) Caption all saved images in bounded concurrency (cached by sha256 + prompt_version).
        caption_map: dict[str, CachedCaptionResult] = {}
        if include_captions and self.captioner is not None:
            caption_inputs: list[CaptionTaskInput] = []
            page_by_url = {str(p["url"]): p for p in page_rows if str(p["status"]) == "parsed"}
            for p_url, im_list in images_by_url.items():
                p_row = page_by_url.get(p_url)
                if p_row is None:
                    continue
                md_text = str(p_row["markdown"] or "")
                title = str(p_row["title"] or "Untitled")
                for im in im_list:
                    sha = str(im["sha256"] or "")
                    fpath = Path(str(im["file_path"] or ""))
                    if not sha or not fpath.exists():
                        continue
                    caption_inputs.append(
                        CaptionTaskInput(
                            sha256=sha,
                            file_path=fpath,
                            article_id=str(im["article_id"]),
                            article_title=title,
                            nearest_heading=str(im["nearest_heading"] or title),
                            paragraph_context=_extract_paragraph_context(
                                md_text, str(im["nearest_heading"] or "")
                            ),
                            alt_text=str(im["alt_text"] or ""),
                        )
                    )
            if caption_inputs:
                results = await self.captioner.caption_batch(
                    caption_inputs, run_id=run_id, prompt_version=prompt_version
                )
                for res in results:
                    caption_map[res.sha256] = res

        articles_indexed = 0
        articles_removed = 0
        total_text_chunks = 0
        total_image_chunks = 0

        for p_row in page_rows:
            status_val = str(p_row["status"])
            article_id = str(p_row["article_id"] or "")
            if not article_id:
                continue

            if status_val == "removed":
                await self.index.set_article_status(article_id, "removed")
                articles_removed += 1
                continue

            if status_val != "parsed":
                continue

            page_url = str(p_row["url"])
            markdown = str(p_row["markdown"] or "")
            if not markdown.strip():
                continue

            img_inputs: list[ImageChunkInput] = []
            if include_captions:
                for im in images_by_url.get(page_url, []):
                    sha = str(im["sha256"] or "")
                    cap_res = caption_map.get(sha)
                    if cap_res is None:
                        continue
                    cap: ImageCaptionOutput = cap_res.caption
                    if cap.is_decorative:
                        continue
                    img_inputs.append(
                        ImageChunkInput(
                            image_sha256=sha,
                            image_url=str(im["image_url"]),
                            nearest_heading=str(im["nearest_heading"] or ""),
                            paragraph_index=int(im["paragraph_index"] or 0),
                            alt_text=str(im["alt_text"] or ""),
                            caption=cap,
                        )
                    )

            chunks = chunk_article(
                article_id=article_id,
                page_url=page_url,
                title=str(p_row["title"] or "Untitled"),
                category=str(p_row["category"] or ""),
                folder=str(p_row["folder"] or ""),
                markdown=markdown,
                article_hash=str(p_row["content_hash"] or ""),
                images=img_inputs,
                status="active",
            )
            if not chunks:
                continue

            vectors = await self.embedder.embed_documents([c.text for c in chunks])
            await self.index.upsert_article_chunks(
                article_id=article_id,
                chunks=chunks,
                embedding_model=self.embedder.model_name,
                vectors=vectors,
            )
            articles_indexed += 1
            total_text_chunks += sum(1 for c in chunks if c.chunk_type == "text")
            total_image_chunks += sum(1 for c in chunks if c.chunk_type == "image")

        unique_caption_results = list(caption_map.values())
        new_captions = sum(1 for r in unique_caption_results if not r.cache_hit)
        cache_hits = sum(1 for r in unique_caption_results if r.cache_hit)
        decorative = sum(1 for r in unique_caption_results if r.caption.is_decorative)
        total_cap_cost = round(sum(r.cost_inr for r in unique_caption_results), 6)
        cost_per_100 = compute_caption_cost_per_100_images(unique_caption_results)

        return IndexRunSummary(
            articles_indexed=articles_indexed,
            articles_skipped_removed=articles_removed,
            text_chunks=total_text_chunks,
            image_chunks=total_image_chunks,
            images_captioned_new=new_captions,
            images_cache_hits=cache_hits,
            images_skipped_decorative=decorative,
            caption_cost_inr=total_cap_cost,
            cost_per_100_images_inr=cost_per_100,
        )
