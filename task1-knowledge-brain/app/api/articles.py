from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Annotated, Literal

import aiosqlite
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from app.answer.expert import ExpertTaskStore
from app.answer.pipeline import VerifiedImageRef
from app.api.deps import ApiNotFoundError, require_api_key
from app.config import Settings, get_settings
from app.crawl.db import CrawlDatabase
from app.memory.index import MemoryIndex


class ArticleResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    article_id: str
    title: str
    url: str
    category: str
    folder: str
    status: Literal["active", "removed"]
    updated_at: str | None
    content_hash: str
    markdown: str
    breadcrumbs: list[str]
    images: list[VerifiedImageRef]
    request_id: str


class SyncRunSummaryModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    started_at: str
    finished_at: str | None
    added: int = Field(ge=0)
    updated: int = Field(ge=0)
    removed: int = Field(ge=0)
    status: Literal["healthy", "suspicious", "skipped", "failed"]
    notes: str | None = None


class FailedPageSummaryModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    error: str
    attempts: int = Field(ge=0)
    updated_at: str


class FreshnessCountsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active_articles: int = Field(ge=0)
    removed_articles: int = Field(ge=0)
    failed_pages: int = Field(ge=0)
    images: int = Field(ge=0)
    chunks: int = Field(ge=0)


class FreshnessResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kb_snapshot_at: str | None
    last_sync_at: str | None
    last_sync_status: Literal["healthy", "suspicious", "skipped", "failed", "never_run"]
    counts: FreshnessCountsModel
    last_run: SyncRunSummaryModel | None
    history: list[SyncRunSummaryModel]
    failed_pages: list[FailedPageSummaryModel]
    request_id: str


router = APIRouter(prefix="/v1", tags=["knowledge"])


@router.get("/articles/{article_id}", response_model=ArticleResponseModel)
async def get_article_by_id(
    article_id: str,
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ArticleResponseModel:
    """Return parsed article Markdown, breadcrumbs, and captioned images from SQLite."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    if not settings.kb_db_path.exists():
        raise ApiNotFoundError(f"Article '{article_id}' not found.")

    await CrawlDatabase(settings.kb_db_path).init_schema()
    index: MemoryIndex = request.app.state.memory_index

    async with aiosqlite.connect(settings.kb_db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT * FROM pages
            WHERE article_id = ?
            ORDER BY CASE status WHEN 'parsed' THEN 0 WHEN 'removed' THEN 1 ELSE 2 END,
                     fetched_at DESC
            LIMIT 1
            """,
            (article_id,),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            raise ApiNotFoundError(f"Article '{article_id}' not found.")

        async with db.execute(
            """
            SELECT sha256 FROM images
            WHERE article_id = ? AND status = 'saved' AND sha256 != ''
            ORDER BY id ASC
            """,
            (article_id,),
        ) as img_cur:
            img_shas = [str(r[0]) for r in await img_cur.fetchall()]

    img_meta = await index.get_images_metadata(img_shas)
    images: list[VerifiedImageRef] = []
    for sha in img_shas:
        meta = img_meta.get(sha)
        if meta is None:
            continue
        local_exists = bool(meta.file_path and Path(meta.file_path).exists())
        images.append(
            VerifiedImageRef(
                image_id=meta.image_id,
                article_id=meta.article_id,
                url=f"/ui/images/{meta.image_id}" if local_exists else meta.image_url,
                caption=meta.caption,
                alt_text=meta.alt_text,
                position=meta.position,
            )
        )

    breadcrumbs = [str(b) for b in json.loads(str(row["breadcrumbs_json"] or "[]"))]
    page_status: Literal["active", "removed"] = (
        "removed" if str(row["status"]) == "removed" else "active"
    )
    return ArticleResponseModel(
        article_id=article_id,
        title=str(row["title"] or f"Article {article_id}"),
        url=str(row["url"]),
        category=str(row["category"] or ""),
        folder=str(row["folder"] or ""),
        status=page_status,
        updated_at=str(row["updated_at_source"]) if row["updated_at_source"] is not None else None,
        content_hash=str(row["content_hash"] or ""),
        markdown=str(row["markdown"] or ""),
        breadcrumbs=breadcrumbs,
        images=images,
        request_id=req_id,
    )


@router.get("/freshness", response_model=FreshnessResponseModel)
async def get_freshness(
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FreshnessResponseModel:
    """Return real KB counts, latest snapshot timestamp, sync history, and failed pages."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    await CrawlDatabase(settings.kb_db_path).init_schema()
    await ExpertTaskStore(settings.kb_db_path).init_schema()
    index: MemoryIndex = request.app.state.memory_index
    await index.init_schema()

    async with aiosqlite.connect(settings.kb_db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT
                SUM(CASE WHEN kind='article' AND status='parsed' THEN 1 ELSE 0 END) AS active_cnt,
                SUM(CASE WHEN status='removed' THEN 1 ELSE 0 END) AS removed_cnt,
                SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS failed_cnt
            FROM pages
            """
        ) as cur:
            page_row = await cur.fetchone()
            active_articles = int(page_row["active_cnt"] or 0) if page_row else 0
            removed_articles = int(page_row["removed_cnt"] or 0) if page_row else 0
            failed_count = int(page_row["failed_cnt"] or 0) if page_row else 0

        async with db.execute("SELECT COUNT(*) FROM images WHERE status='saved'") as img_cur:
            img_row = await img_cur.fetchone()
            images_count = int(img_row[0]) if img_row else 0

        async with db.execute("SELECT COUNT(*) FROM chunks WHERE status='active'") as chk_cur:
            chk_row = await chk_cur.fetchone()
            chunks_count = int(chk_row[0]) if chk_row else 0

        async with db.execute(
            """
            SELECT url, COALESCE(error, 'Unknown fetch/parse failure') AS err,
                   attempts, COALESCE(fetched_at, '') AS updated_at
            FROM pages
            WHERE status = 'failed'
            ORDER BY fetched_at DESC
            LIMIT 25
            """
        ) as fail_cur:
            failed_rows = await fail_cur.fetchall()

        async with db.execute(
            "SELECT * FROM sync_runs ORDER BY started_at DESC LIMIT 10"
        ) as sync_cur:
            sync_rows = await sync_cur.fetchall()

    failed_pages = [
        FailedPageSummaryModel(
            url=str(r["url"]),
            error=str(r["err"]),
            attempts=int(r["attempts"] or 0),
            updated_at=str(r["updated_at"]),
        )
        for r in failed_rows
    ]
    history: list[SyncRunSummaryModel] = []
    for r in sync_rows:
        st_raw = str(r["status"])
        st: Literal["healthy", "suspicious", "skipped", "failed"] = (
            "suspicious"
            if st_raw == "suspicious"
            else (
                "skipped"
                if st_raw == "skipped"
                else ("failed" if st_raw == "failed" else "healthy")
            )
        )
        history.append(
            SyncRunSummaryModel(
                run_id=str(r["run_id"]),
                started_at=str(r["started_at"]),
                finished_at=str(r["finished_at"]) if r["finished_at"] is not None else None,
                added=int(r["added"] or 0),
                updated=int(r["updated"] or 0),
                removed=int(r["removed"] or 0),
                status=st,
                notes=str(r["notes"]) if r["notes"] is not None else None,
            )
        )

    last_run = history[0] if history else None
    last_sync_status: Literal["healthy", "suspicious", "skipped", "failed", "never_run"] = (
        last_run.status if last_run is not None else "never_run"
    )
    last_sync_at = (last_run.finished_at or last_run.started_at) if last_run is not None else None
    snapshot_at = await index.get_latest_snapshot_at() if chunks_count > 0 else None

    return FreshnessResponseModel(
        kb_snapshot_at=snapshot_at,
        last_sync_at=last_sync_at,
        last_sync_status=last_sync_status,
        counts=FreshnessCountsModel(
            active_articles=active_articles,
            removed_articles=removed_articles,
            failed_pages=failed_count,
            images=images_count,
            chunks=chunks_count,
        ),
        last_run=last_run,
        history=history,
        failed_pages=failed_pages,
        request_id=req_id,
    )
