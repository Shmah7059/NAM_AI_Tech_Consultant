from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import aiosqlite
from pydantic import BaseModel, ConfigDict, Field

from app.memory.chunker import ChunkRecord, estimate_tokens
from app.memory.embeddings import EmbeddingProvider
from app.memory.index import MemoryIndex, SearchHit

ExpertTaskStatus = Literal["open", "answered", "needs_review"]

_EXPERT_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS expert_tasks (
    task_id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('open', 'answered', 'needs_review')),
    conversation_id TEXT,
    source TEXT NOT NULL DEFAULT 'chat',
    retrieved_snapshot_json TEXT NOT NULL DEFAULT '[]',
    answer_markdown TEXT,
    author TEXT,
    published_chunk_id TEXT,
    linked_article_ids_json TEXT NOT NULL DEFAULT '[]',
    linked_article_hashes_json TEXT NOT NULL DEFAULT '{}',
    review_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_expert_tasks_status ON expert_tasks(status, created_at DESC);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    conversation_id TEXT,
    request_id TEXT,
    question TEXT NOT NULL,
    rating TEXT NOT NULL CHECK(rating IN ('helpful', 'not_helpful')),
    comment TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    added INTEGER NOT NULL DEFAULT 0,
    updated INTEGER NOT NULL DEFAULT 0,
    removed INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK(status IN ('healthy', 'suspicious', 'failed')),
    notes TEXT
);
"""


def _now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class ExpertTaskModel(BaseModel):
    """OpenAPI ExpertTask representation (`additionalProperties: false`)."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    question: str
    status: ExpertTaskStatus
    conversation_id: str | None = None
    source: str = "chat"
    retrieved_snapshot: list[SearchHit] = Field(default_factory=list)
    answer_markdown: str | None = None
    author: str | None = None
    published_chunk_id: str | None = None
    created_at: str
    updated_at: str


class ExpertPublishResult(BaseModel):
    """Result returned by publishing an expert answer."""

    task: ExpertTaskModel
    published_chunk_id: str | None
    linked_article_hashes: dict[str, str]


class FeedbackRecord(BaseModel):
    """Recorded user rating on a chat response."""

    feedback_id: str
    conversation_id: str | None
    request_id: str | None
    question: str
    rating: Literal["helpful", "not_helpful"]
    comment: str = ""
    created_at: str


class ExpertTaskStore:
    """Async SQLite repository for human-expert tasks, article-version links, and UI feedback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    async def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(_EXPERT_DDL)
            await db.commit()

    @staticmethod
    def _row_to_task(row: aiosqlite.Row) -> ExpertTaskModel:
        raw_snap = json.loads(str(row["retrieved_snapshot_json"] or "[]"))
        snapshot = [SearchHit.model_validate(item) for item in raw_snap]
        raw_status = str(row["status"])
        status: ExpertTaskStatus = "open"
        if raw_status == "answered":
            status = "answered"
        elif raw_status == "needs_review":
            status = "needs_review"

        return ExpertTaskModel(
            task_id=str(row["task_id"]),
            question=str(row["question"]),
            status=status,
            conversation_id=(
                str(row["conversation_id"]) if row["conversation_id"] is not None else None
            ),
            source=str(row["source"] or "chat"),
            retrieved_snapshot=snapshot,
            answer_markdown=(
                str(row["answer_markdown"]) if row["answer_markdown"] is not None else None
            ),
            author=str(row["author"]) if row["author"] is not None else None,
            published_chunk_id=(
                str(row["published_chunk_id"]) if row["published_chunk_id"] is not None else None
            ),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    async def create_task(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        source: str = "chat",
        retrieved_snapshot: list[SearchHit] | None = None,
    ) -> ExpertTaskModel:
        """Persist a new open expert task capturing snapshot evidence and article hashes."""
        await self.init_schema()
        snapshot = retrieved_snapshot or []
        linked_ids = list(
            dict.fromkeys(
                h.article_id for h in snapshot if h.article_id and h.chunk_type != "expert"
            )
        )
        linked_hashes: dict[str, str] = {}
        for h in snapshot:
            if h.article_id and h.article_hash and h.chunk_type != "expert":
                linked_hashes[h.article_id] = h.article_hash

        # Augment hashes from the live pages table if snapshot hits omitted content_hash.
        if linked_ids:
            async with aiosqlite.connect(self.db_path) as db:
                db.row_factory = aiosqlite.Row
                async with db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='pages'"
                ) as tbl_cur:
                    if await tbl_cur.fetchone():
                        placeholders = ", ".join("?" for _ in linked_ids)
                        sql = (
                            "SELECT article_id, content_hash FROM pages "
                            f"WHERE article_id IN ({placeholders}) "
                            "AND content_hash IS NOT NULL"
                        )
                        async with db.execute(sql, tuple(linked_ids)) as cur:
                            for r in await cur.fetchall():
                                aid = str(r["article_id"])
                                chash = str(r["content_hash"])
                                if aid and chash:
                                    linked_hashes[aid] = chash

        now = _now_iso()
        task_id = f"exp-{uuid.uuid4().hex[:10]}"
        snap_json = json.dumps([h.model_dump() for h in snapshot])

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO expert_tasks (
                    task_id, question, status, conversation_id, source,
                    retrieved_snapshot_json, linked_article_ids_json,
                    linked_article_hashes_json, created_at, updated_at
                ) VALUES (?, ?, 'open', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    question.strip(),
                    conversation_id,
                    source,
                    snap_json,
                    json.dumps(linked_ids),
                    json.dumps(linked_hashes, sort_keys=True),
                    now,
                    now,
                ),
            )
            await db.commit()

        return ExpertTaskModel(
            task_id=task_id,
            question=question.strip(),
            status="open",
            conversation_id=conversation_id,
            source=source,
            retrieved_snapshot=snapshot,
            answer_markdown=None,
            author=None,
            published_chunk_id=None,
            created_at=now,
            updated_at=now,
        )

    async def get_task(self, task_id: str) -> ExpertTaskModel | None:
        if not self.db_path.exists():
            return None
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM expert_tasks WHERE task_id = ?", (task_id,)
            ) as cursor:
                row = await cursor.fetchone()
                return self._row_to_task(row) if row is not None else None

    async def list_tasks(self, *, status: ExpertTaskStatus | None = None) -> list[ExpertTaskModel]:
        if not self.db_path.exists():
            return []
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if status is None:
                sql = "SELECT * FROM expert_tasks ORDER BY created_at DESC"
                params: tuple[str, ...] = ()
            else:
                sql = "SELECT * FROM expert_tasks WHERE status = ? ORDER BY created_at DESC"
                params = (status,)
            async with db.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_task(r) for r in rows]

    async def get_linked_article_hashes(self, task_id: str) -> dict[str, str]:
        """Return persisted `{article_id: content_hash}` links used by Prompt 5 change flagging."""
        if not self.db_path.exists():
            return {}
        await self.init_schema()
        async with (
            aiosqlite.connect(self.db_path) as db,
            db.execute(
                "SELECT linked_article_hashes_json FROM expert_tasks WHERE task_id = ?",
                (task_id,),
            ) as cursor,
        ):
            row = await cursor.fetchone()
            if not row or not row[0]:
                return {}
            raw = json.loads(str(row[0]))
            return {str(k): str(v) for k, v in raw.items()}

    async def answer_and_publish(
        self,
        *,
        task_id: str,
        answer_markdown: str,
        author: str,
        publish_to_memory: bool,
        memory_index: MemoryIndex,
        embedder: EmbeddingProvider,
        base_url: str = "http://localhost:8001",
    ) -> ExpertPublishResult | None:
        """Record an expert answer and optionally index it immediately with version links."""
        await self.init_schema()
        existing = await self.get_task(task_id)
        if existing is None:
            return None

        linked_hashes = await self.get_linked_article_hashes(task_id)
        # Preserve every referenced snapshot article hash so Prompt 5 detects upstream drift.
        for snap in existing.retrieved_snapshot:
            if snap.article_id and snap.article_id not in linked_hashes and snap.article_hash:
                linked_hashes[snap.article_id] = snap.article_hash
        linked_ids = list(dict.fromkeys([*linked_hashes.keys()]))

        now = _now_iso()
        published_chunk_id: str | None = None

        if publish_to_memory:
            published_chunk_id = f"chk_exp_{task_id}"
            category = (
                existing.retrieved_snapshot[0].category
                if existing.retrieved_snapshot
                else "Expert Verified"
            )
            cleaned_base = base_url.rstrip("/")
            chunk_text = (
                f"[Expert-Verified | Author: {author.strip()} | Task: {task_id} | "
                f"Published: {now[:10]}]\n"
                f"Question: {existing.question}\n"
                f"Expert Answer: {answer_markdown.strip()}"
            )
            snippet = answer_markdown.strip().replace("\n", " ")[:220]
            version_payload = json.dumps(linked_hashes, sort_keys=True)
            chunk = ChunkRecord(
                chunk_id=published_chunk_id,
                article_id=f"expert:{task_id}",
                page_url=f"{cleaned_base}/expert#task-{task_id}",
                title=f"Expert Verified: {existing.question[:90]}",
                category=category,
                folder=f"Expert ({author.strip()})",
                chunk_type="expert",
                heading_path=f"Expert Answer by {author.strip()}",
                snippet=snippet or existing.question[:120],
                text=chunk_text,
                token_count=estimate_tokens(chunk_text),
                image_ids=[],
                image_url=None,
                position=f"expert:{task_id}",
                article_hash=version_payload,
                status="active",
            )
            vectors = await embedder.embed_documents([chunk.text])
            await memory_index.upsert_expert_chunk(
                chunk=chunk,
                embedding_model=embedder.model_name,
                vector=vectors[0],
            )

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE expert_tasks
                SET status = 'answered',
                    answer_markdown = ?,
                    author = ?,
                    published_chunk_id = ?,
                    linked_article_ids_json = ?,
                    linked_article_hashes_json = ?,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (
                    answer_markdown.strip(),
                    author.strip(),
                    published_chunk_id,
                    json.dumps(linked_ids),
                    json.dumps(linked_hashes, sort_keys=True),
                    now,
                    task_id,
                ),
            )
            await db.commit()

        updated_task = existing.model_copy(
            update={
                "status": "answered",
                "answer_markdown": answer_markdown.strip(),
                "author": author.strip(),
                "published_chunk_id": published_chunk_id,
                "updated_at": now,
            }
        )
        return ExpertPublishResult(
            task=updated_task,
            published_chunk_id=published_chunk_id,
            linked_article_hashes=linked_hashes,
        )

    async def save_feedback(
        self,
        *,
        question: str,
        rating: Literal["helpful", "not_helpful"],
        conversation_id: str | None = None,
        request_id: str | None = None,
        comment: str = "",
    ) -> FeedbackRecord:
        await self.init_schema()
        fb_id = f"fb-{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO feedback (
                    feedback_id, conversation_id, request_id, question, rating, comment, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (fb_id, conversation_id, request_id, question, rating, comment.strip(), now),
            )
            await db.commit()
        return FeedbackRecord(
            feedback_id=fb_id,
            conversation_id=conversation_id,
            request_id=request_id,
            question=question,
            rating=rating,
            comment=comment.strip(),
            created_at=now,
        )
