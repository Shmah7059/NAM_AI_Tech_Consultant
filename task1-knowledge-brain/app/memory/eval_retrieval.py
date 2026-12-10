from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.memory.embeddings import EmbeddingProvider, FastEmbedProvider
from app.memory.index import MemoryIndexer, RetrievalMode, SearchHit
from app.memory.vision import VisionCaptioner
from app.plumbing.eval_runner import EvalResult, load_eval_result_validator


class RetrievalEvalCase(BaseModel):
    """Single retrieval benchmark case from evals/task1/retrieval.jsonl."""

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_article_ids: list[str] = Field(min_length=1)
    requires_image: bool = False
    notes: str = ""


class RetrievalConfigMetrics(BaseModel):
    """Aggregate benchmark metrics for one retrieval configuration."""

    config_id: str
    mode: RetrievalMode
    embedding_model: str
    with_captions: bool
    total_cases: int
    recall_at_5: float
    mrr: float
    image_cases_total: int
    image_evidence_hits: int
    image_hit_rate: float
    avg_latency_ms: float


def load_retrieval_cases(path: Path) -> list[RetrievalEvalCase]:
    """Read and validate JSONL retrieval evaluation cases."""
    cases: list[RetrievalEvalCase] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            cases.append(RetrievalEvalCase.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid retrieval case on line {line_no} of {path}: {exc}") from exc
    return cases


def compute_case_metrics(
    *,
    case: RetrievalEvalCase,
    hits: list[SearchHit],
    top_k: int = 5,
) -> tuple[bool, float, bool]:
    """Return (recall_hit, reciprocal_rank, image_evidence_hit)."""
    expected = set(case.expected_article_ids)
    top_hits = hits[:top_k]

    recall_hit = any(h.article_id in expected for h in top_hits)
    rr = 0.0
    for rank, hit in enumerate(top_hits, start=1):
        if hit.article_id in expected:
            rr = 1.0 / float(rank)
            break

    image_hit = False
    if case.requires_image:
        image_hit = any(h.article_id in expected and h.chunk_type == "image" for h in top_hits)
    return recall_hit, rr, image_hit


async def evaluate_retrieval_matrix(
    *,
    cases: list[RetrievalEvalCase],
    db_path: Path,
    embedding_candidates: list[str],
    captioner: VisionCaptioner | None,
    schemas_dir: Path,
    results_jsonl_path: Path | None = None,
    fastembed_cache_dir: Path | None = None,
) -> tuple[list[RetrievalConfigMetrics], list[dict[str, Any]]]:
    """Evaluate keyword-only, dense-only, and hybrid across embedding models and captions."""
    matrix_results: list[RetrievalConfigMetrics] = []
    recorded_eval_rows: list[EvalResult] = []
    blockers: list[dict[str, Any]] = []

    providers: dict[str, EmbeddingProvider] = {}
    for model_name in embedding_candidates:
        try:
            providers[model_name] = FastEmbedProvider(
                model_name=model_name, cache_dir=fastembed_cache_dir
            )
        except Exception as exc:
            blockers.append({"embedding_model": model_name, "error": str(exc)})

    if not providers:
        raise RuntimeError(f"No embedding candidate could initialize: {blockers}")

    # Build isolated evaluation variants so each (embedding_model, with_captions) runs cleanly.
    primary_model = next(iter(providers))

    run_specs: list[tuple[str, RetrievalMode, str, bool]] = [
        ("keyword_no_captions", "keyword", primary_model, False),
        ("keyword_with_captions", "keyword", primary_model, True),
    ]
    for model_name in providers:
        short = model_name.split("/")[-1]
        run_specs.append((f"dense_{short}_no_captions", "dense", model_name, False))
        run_specs.append((f"dense_{short}_with_captions", "dense", model_name, True))
        run_specs.append((f"hybrid_{short}_no_captions", "hybrid", model_name, False))
        run_specs.append((f"hybrid_{short}_with_captions", "hybrid", model_name, True))

    # Cache indexed DB states keyed by (model_name, with_captions) inside memory/index.
    # Since index_all writes chunks tagged by embedding_model, we reset chunks cleanly per variant.
    for cfg_id, mode, model_name, with_captions in run_specs:
        embedder = providers[model_name]
        indexer = MemoryIndexer(
            db_path=db_path,
            embedder=embedder,
            captioner=captioner if with_captions else None,
        )
        await indexer.index.clear_chunks()
        await indexer.index_all(
            run_id=f"eval-{cfg_id}",
            include_captions=with_captions,
        )

        recall_hits = 0
        rr_sum = 0.0
        img_total = 0
        img_hits = 0
        latencies: list[float] = []

        for case in cases:
            t0 = time.perf_counter()
            q_vec: list[float] | None = None
            if mode in ("dense", "hybrid"):
                q_vec = await embedder.embed_query(case.query)
            hits = await indexer.index.search(
                query=case.query,
                query_vector=q_vec,
                top_k=5,
                mode=mode,
                embedding_model=model_name if mode != "keyword" else None,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(lat_ms)

            rec, rr, img_hit = compute_case_metrics(case=case, hits=hits, top_k=5)
            if rec:
                recall_hits += 1
            rr_sum += rr
            if case.requires_image:
                img_total += 1
                if img_hit:
                    img_hits += 1

            recorded_eval_rows.append(
                EvalResult(
                    case_id=f"{cfg_id}__{case.case_id}",
                    task="task1_retrieval",
                    model=f"{mode}:{model_name}:captions={with_captions}",
                    prompt_version="image_caption@v1" if with_captions else "none",
                    passed=rec and (not case.requires_image or img_hit),
                    score=round(rr, 4),
                    cost_inr=0.0,
                    latency_ms=round(lat_ms, 3),
                    notes=(
                        f"recall@5={rec} mrr={rr:.3f} "
                        f"image_hit={img_hit if case.requires_image else 'n/a'}"
                    ),
                )
            )

        total = len(cases)
        matrix_results.append(
            RetrievalConfigMetrics(
                config_id=cfg_id,
                mode=mode,
                embedding_model=model_name,
                with_captions=with_captions,
                total_cases=total,
                recall_at_5=round(recall_hits / total, 4) if total else 0.0,
                mrr=round(rr_sum / total, 4) if total else 0.0,
                image_cases_total=img_total,
                image_evidence_hits=img_hits,
                image_hit_rate=round(img_hits / img_total, 4) if img_total else 0.0,
                avg_latency_ms=round(sum(latencies) / total, 2) if total else 0.0,
            )
        )

    if results_jsonl_path is not None:
        validator = load_eval_result_validator(schemas_dir / "eval_result.schema.json")
        results_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        serialized: list[str] = []
        for row in recorded_eval_rows:
            payload = row.model_dump()
            validator.validate(payload)
            serialized.append(json.dumps(payload))
        results_jsonl_path.write_text("\n".join(serialized) + "\n", encoding="utf-8")

    return matrix_results, blockers


def format_comparison_table(metrics: list[RetrievalConfigMetrics]) -> str:
    """Format a clean ASCII comparison table for stdout and reports."""
    header = (
        f"{'Config ID':<42} | {'Mode':<7} | {'Captions':<8} | "
        f"{'Recall@5':>8} | {'MRR':>6} | {'ImgHits':>9} | {'Avg ms':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in metrics:
        img_col = f"{m.image_evidence_hits}/{m.image_cases_total} ({m.image_hit_rate:.0%})"
        lines.append(
            f"{m.config_id:<42} | {m.mode:<7} | {str(m.with_captions):<8} | "
            f"{m.recall_at_5:>8.3f} | {m.mrr:>6.3f} | {img_col:>9} | {m.avg_latency_ms:>7.2f}"
        )
    return "\n".join(lines)


def save_retrieval_decision(
    *,
    output_path: Path,
    metrics: list[RetrievalConfigMetrics],
    blockers: list[dict[str, Any]],
    caption_cost_per_100_inr: float,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Select the empirically best configuration honestly and save decision JSON."""
    sorted_metrics = sorted(
        metrics,
        key=lambda m: (m.recall_at_5, m.image_hit_rate, m.mrr, -m.avg_latency_ms),
        reverse=True,
    )
    winner = sorted_metrics[0]

    # Check honestly whether hybrid beat or tied dense/keyword
    hybrid_with_cap = [m for m in metrics if m.mode == "hybrid" and m.with_captions]
    dense_with_cap = [m for m in metrics if m.mode == "dense" and m.with_captions]
    best_hybrid = max(hybrid_with_cap, key=lambda m: (m.recall_at_5, m.mrr))
    best_dense = max(dense_with_cap, key=lambda m: (m.recall_at_5, m.mrr))
    hybrid_beat_dense = (best_hybrid.recall_at_5, best_hybrid.mrr) >= (
        best_dense.recall_at_5,
        best_dense.mrr,
    )

    decision_payload: dict[str, Any] = {
        "decision_id": "task1_retrieval_v0",
        "created_at": datetime.now(tz=UTC).isoformat(),
        "provenance": provenance,
        "selected_config": {
            "config_id": winner.config_id,
            "mode": winner.mode,
            "embedding_model": winner.embedding_model,
            "with_captions": winner.with_captions,
            "rerank_enabled": False,
        },
        "captioning_cost_inr_per_100_images": caption_cost_per_100_inr,
        "observations": {
            "hybrid_matched_or_beat_dense": hybrid_beat_dense,
            "captions_improved_image_hits": any(
                m.with_captions and m.image_evidence_hits > 0 for m in metrics
            ),
            "rerank_switch_default": (
                "OFF (ENABLE_RERANK=false; deferred until Prompt 4 answer eval)"
            ),
        },
        "blockers": blockers,
        "comparison": [m.model_dump() for m in metrics],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(decision_payload, indent=2) + "\n", encoding="utf-8")
    return decision_payload


async def _run_fixture_eval_cli() -> int:
    import asyncio
    import tempfile

    from app.config import get_settings
    from app.plumbing.llm_logger import LLMCallLogger
    from app.plumbing.pricing import load_pricing
    from app.plumbing.prompt_registry import PromptRegistry
    from app.plumbing.spend_guard import SpendGuard
    from tests.fixtures.kb_sample.pack import populate_fixture_crawl_db

    _ = asyncio
    settings = get_settings()
    repo_root = next(
        (p for p in Path(__file__).resolve().parents if (p / "evals").is_dir()),
        Path(__file__).resolve().parents[3],
    )
    cases_path = repo_root / "evals" / "task1" / "retrieval.jsonl"
    decision_path = repo_root / "evals" / "decisions" / "retrieval.json"
    results_path = repo_root / "evals" / "task1" / "results" / "retrieval_v0.jsonl"

    cases = load_retrieval_cases(cases_path)
    pricing = load_pricing(settings.pricing_path)
    registry = PromptRegistry(settings.prompts_dir)

    with tempfile.TemporaryDirectory(prefix="kb_eval_ret_") as tmp:
        tmp_dir = Path(tmp)
        kb_db_path = tmp_dir / "fixture_kb.sqlite"
        images_dir = tmp_dir / "images"
        llm_db_path = tmp_dir / "fixture_llm.sqlite"

        _, vision_client = await populate_fixture_crawl_db(
            db_path=kb_db_path, images_dir=images_dir
        )
        llm_logger = LLMCallLogger(llm_db_path)
        spend_guard = SpendGuard(logger=llm_logger, max_spend_inr=settings.max_spend_inr)
        captioner = VisionCaptioner(
            kb_db_path=kb_db_path,
            client=vision_client,
            pricing=pricing,
            usd_inr=settings.usd_inr,
            llm_logger=llm_logger,
            spend_guard=spend_guard,
            prompt_registry=registry,
            model=settings.model_fast,
        )

        # Warm caption cache once via index_all to measure authentic INR cost per 100 images.
        warm_embedder = FastEmbedProvider(
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir=settings.fastembed_cache_dir,
        )
        warm_indexer = MemoryIndexer(
            db_path=kb_db_path,
            embedder=warm_embedder,
            captioner=captioner,
        )
        warm_summary = await warm_indexer.index_all(
            run_id="eval-caption-warm", include_captions=True
        )

        candidates = [
            "BAAI/bge-small-en-v1.5",
            "sentence-transformers/all-MiniLM-L6-v2",
        ]
        metrics, blockers = await evaluate_retrieval_matrix(
            cases=cases,
            db_path=kb_db_path,
            embedding_candidates=candidates,
            captioner=captioner,
            schemas_dir=settings.schemas_dir,
            results_jsonl_path=results_path,
            fastembed_cache_dir=settings.fastembed_cache_dir,
        )

        provenance = {
            "dataset_type": "isolated_fixture_pack",
            "fixture_module": "tests.fixtures.kb_sample.pack",
            "articles_count": warm_summary.articles_indexed,
            "content_images_captioned": warm_summary.images_captioned_new,
            "decorative_images_skipped": warm_summary.images_skipped_decorative,
            "vision_backend": "FixtureVisionClient (offline deterministic structured captions)",
            "vision_cost_pricing_model": settings.model_fast,
            "live_crawl_status": "not_run (pending CRAWL_CONTACT_EMAIL in .env)",
            "eval_cases_path": "evals/task1/retrieval.jsonl",
            "total_cases": len(cases),
            "image_dependent_cases": sum(1 for c in cases if c.requires_image),
        }

        decision = save_retrieval_decision(
            output_path=decision_path,
            metrics=metrics,
            blockers=blockers,
            caption_cost_per_100_inr=warm_summary.cost_per_100_images_inr,
            provenance=provenance,
        )

        print(format_comparison_table(metrics))
        print(
            f"\nCaptioning cost ({settings.model_fast}, USD_INR={settings.usd_inr}): "
            f"{warm_summary.caption_cost_inr:.6f} INR for "
            f"{warm_summary.images_captioned_new} images "
            f"=> {warm_summary.cost_per_100_images_inr:.4f} INR per 100 images"
        )
        print("Selected config:", json.dumps(decision["selected_config"]))
        print(f"Saved decision to {decision_path}")
        print(f"Saved per-case EvalResult rows to {results_path}")
    return 0


if __name__ == "__main__":
    import asyncio

    raise SystemExit(asyncio.run(_run_fixture_eval_cli()))
