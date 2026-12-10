from __future__ import annotations

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings, get_settings
from app.memory.embeddings import EmbeddingProvider
from app.memory.index import MemoryIndex, SearchFilterSpec, SearchHit
from app.memory.rerank import OptionalReranker


class ApiUnauthorizedError(Exception):
    """Raised when X-API-Key header is missing or invalid."""


class SearchFiltersModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str | None = None
    folder: str | None = None
    type: Literal["text", "image", "expert"] | None = None


class SearchRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    filters: SearchFiltersModel | None = None


class SearchResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    passages: list[SearchHit]
    total: int
    kb_snapshot_at: str
    request_id: str


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str:
    if not x_api_key or x_api_key != settings.task1_api_key:
        raise ApiUnauthorizedError("Missing or invalid X-API-Key header.")
    return x_api_key


router = APIRouter(prefix="/v1", tags=["retrieval"])


@router.post("/search", response_model=SearchResponseModel)
async def search_knowledge_brain(
    payload: SearchRequestModel,
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SearchResponseModel:
    """Hybrid dense + FTS5 RRF search matching contracts/task1.openapi.yaml."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    index: MemoryIndex = request.app.state.memory_index
    embedder: EmbeddingProvider | None = getattr(request.app.state, "embedder", None)
    reranker: OptionalReranker | None = getattr(request.app.state, "reranker", None)

    filter_spec: SearchFilterSpec | None = None
    if payload.filters is not None:
        filter_spec = SearchFilterSpec(
            category=payload.filters.category,
            folder=payload.filters.folder,
            chunk_type=payload.filters.type,
        )

    query_vec: list[float] | None = None
    if embedder is not None:
        query_vec = await embedder.embed_query(payload.query)

    mode: Literal["hybrid", "keyword"] = "hybrid" if query_vec is not None else "keyword"
    fetch_k = payload.top_k * 2 if (reranker is not None and reranker.enabled) else payload.top_k
    hits = await index.search(
        query=payload.query,
        query_vector=query_vec,
        top_k=fetch_k,
        filters=filter_spec,
        mode=mode,
        embedding_model=embedder.model_name if embedder is not None else None,
    )

    if reranker is not None and reranker.enabled:
        hits = await reranker.rerank_hits(
            query=payload.query,
            hits=hits,
            top_k=payload.top_k,
            run_id=f"search-{req_id}",
        )
    else:
        hits = hits[: payload.top_k]

    snapshot_at = await index.get_latest_snapshot_at()
    return SearchResponseModel(
        query=payload.query,
        passages=hits,
        total=len(hits),
        kb_snapshot_at=snapshot_at,
        request_id=req_id,
    )
