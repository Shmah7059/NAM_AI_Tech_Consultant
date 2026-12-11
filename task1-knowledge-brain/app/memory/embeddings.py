from __future__ import annotations

import asyncio
import gc
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
from fastembed import TextEmbedding


class EmbeddingProvider(Protocol):
    """Swappable text embedding interface."""

    @property
    def model_name(self) -> str: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


def _l2_normalize(vec: npt.NDArray[np.float32]) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        return [float(x) for x in vec.tolist()]
    normalized = vec / norm
    return [float(x) for x in normalized.tolist()]


class FastEmbedProvider:
    """Local open ONNX embedding provider via fastembed (zero extra API key)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        cache_dir: Path | None = None,
    ) -> None:
        self._model_name = model_name
        cache_str = str(cache_dir) if cache_dir is not None else None
        # Prefer local cached ONNX files first so tests/offline runs never block on HF Hub.
        try:
            self._embedder = TextEmbedding(
                model_name=model_name,
                cache_dir=cache_str,
                local_files_only=True,
            )
        except Exception:
            self._embedder = TextEmbedding(
                model_name=model_name,
                cache_dir=cache_str,
            )

    @property
    def model_name(self) -> str:
        return self._model_name

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = list(self._embedder.embed(texts))
        return [_l2_normalize(np.asarray(v, dtype=np.float32)) for v in vecs]

    def _embed_query_sync(self, text: str) -> list[float]:
        vecs = list(self._embedder.query_embed(text))
        return _l2_normalize(np.asarray(vecs[0], dtype=np.float32))

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_query_sync, text)

    def close(self) -> None:
        """Release ONNX Runtime session handles promptly (critical for Windows temp cleanup)."""
        embedder = getattr(self, "_embedder", None)
        if embedder is not None:
            self._embedder = None  # type: ignore[assignment]
            del embedder
            gc.collect()
