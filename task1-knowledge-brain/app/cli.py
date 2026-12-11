from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from app.answer.eval_answer import run_cli_eval
from app.config import Settings, get_settings
from app.crawl.db import CrawlDatabase
from app.crawl.fetcher import PoliteFetcher
from app.crawl.runner import CrawlRunner, is_local_url
from app.crawl.service import sync_knowledge_base
from app.crawl.sync import SyncAlreadyRunningError
from app.memory.embeddings import FastEmbedProvider
from app.memory.index import MemoryIndexer
from app.memory.vision import (
    AnthropicVisionClient,
    FixtureVisionClient,
    VisionCaptioner,
    VisionClientProtocol,
)
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard


def _has_real_contact_email(settings: Settings) -> bool:
    env_path = Path(".env")
    # Also check repo root .env if invoked inside task1-knowledge-brain
    root_env = Path(__file__).resolve().parents[2] / ".env"
    has_env_var = bool(os.environ.get("CRAWL_CONTACT_EMAIL", "").strip())
    has_env_file = env_path.exists() or root_env.exists()
    email = settings.crawl_contact_email.strip().lower()
    if email == "you@example.com":
        return False
    return has_env_var or has_env_file


async def _run_crawl(args: argparse.Namespace) -> int:
    get_settings.cache_clear()
    settings = get_settings()

    sitemap_url = args.sitemap_url or settings.crawl_sitemap_url
    db_path = Path(args.db_path) if args.db_path else settings.kb_db_path
    images_dir = Path(args.images_dir) if args.images_dir else settings.images_dir
    min_delay = args.min_delay if args.min_delay is not None else settings.crawl_min_delay_s
    max_delay = args.max_delay if args.max_delay is not None else settings.crawl_max_delay_s

    if not args.dry_run and not is_local_url(sitemap_url) and not _has_real_contact_email(settings):
        print(
            "ERROR: Live crawl requires a real CRAWL_CONTACT_EMAIL set in .env or environment "
            "(not the placeholder you@example.com).",
            file=sys.stderr,
        )
        return 2

    db = CrawlDatabase(db_path)
    await db.init_schema()

    async with PoliteFetcher(
        contact_email=settings.crawl_contact_email,
        concurrency=settings.crawl_concurrency,
        min_delay_s=min_delay,
        max_delay_s=max_delay,
        max_attempts=settings.crawl_max_attempts,
        timeout_s=settings.crawl_timeout_s,
        kill_switch_path=settings.kill_switch_path,
    ) as fetcher:
        runner = CrawlRunner(
            db=db,
            fetcher=fetcher,
            images_dir=images_dir,
            sitemap_url=sitemap_url,
            batch_size=settings.crawl_batch_size,
            batch_pause_s=settings.crawl_batch_pause_s,
            concurrency=settings.crawl_concurrency,
        )
        outcome = await runner.run(
            limit=args.limit,
            dry_run=args.dry_run,
            resume=args.resume,
        )

    print(
        json.dumps(
            {
                "run_id": outcome.run_id,
                "status": outcome.status,
                "dry_run": outcome.dry_run,
                "target_limit": outcome.target_limit,
                "estimated_seconds": outcome.estimated_seconds,
                "discovered_count": outcome.discovered_count,
                "fetched_count": outcome.fetched_count,
                "parsed_count": outcome.parsed_count,
                "skipped_count": outcome.skipped_count,
                "failed_count": outcome.failed_count,
                "images_saved": outcome.images_saved,
                "planned_urls": outcome.planned_urls if outcome.dry_run else [],
                "notes": outcome.notes,
            },
            indent=2,
        )
    )
    return 0 if outcome.status in ("completed", "dry_run", "nothing_to_resume") else 1


async def _run_status(args: argparse.Namespace) -> int:
    get_settings.cache_clear()
    settings = get_settings()
    db_path = Path(args.db_path) if args.db_path else settings.kb_db_path
    db = CrawlDatabase(db_path)
    summary = await db.get_status_summary()
    print(summary.model_dump_json(indent=2))
    return 0


async def _run_index(args: argparse.Namespace) -> int:
    get_settings.cache_clear()
    settings = get_settings()
    db_path = Path(args.db_path) if args.db_path else settings.kb_db_path
    embedding_model = args.embedding_model or settings.embedding_model
    pricing = load_pricing(settings.pricing_path)
    logger = LLMCallLogger(settings.llm_log_db_path)
    guard = SpendGuard(logger=logger, max_spend_inr=settings.max_spend_inr)
    registry = PromptRegistry(settings.prompts_dir)

    vision_client: VisionClientProtocol
    if args.offline_fixture:
        vision_client = FixtureVisionClient()
    else:
        if not settings.anthropic_api_key.strip():
            print(
                "ERROR: Live image captioning requires ANTHROPIC_API_KEY in .env "
                "(or pass --offline-fixture for fixture testing).",
                file=sys.stderr,
            )
            return 2
        vision_client = AnthropicVisionClient(
            api_key=settings.anthropic_api_key,
            timeout_s=settings.vision_timeout_s,
        )

    captioner = VisionCaptioner(
        kb_db_path=db_path,
        client=vision_client,
        pricing=pricing,
        usd_inr=settings.usd_inr,
        llm_logger=logger,
        spend_guard=guard,
        prompt_registry=registry,
        model=settings.model_fast,
        concurrency=settings.vision_concurrency,
        max_attempts=settings.vision_max_attempts,
    )
    embedder = FastEmbedProvider(
        model_name=embedding_model,
        cache_dir=settings.fastembed_cache_dir,
    )
    indexer = MemoryIndexer(
        db_path=db_path,
        embedder=embedder,
        captioner=captioner,
    )
    summary = await indexer.index_all(
        run_id=f"index-{embedding_model.split('/')[-1]}",
        include_captions=not args.no_captions,
    )
    print(
        json.dumps(
            {
                "articles_indexed": summary.articles_indexed,
                "articles_skipped_removed": summary.articles_skipped_removed,
                "text_chunks": summary.text_chunks,
                "image_chunks": summary.image_chunks,
                "images_captioned_new": summary.images_captioned_new,
                "images_cache_hits": summary.images_cache_hits,
                "images_skipped_decorative": summary.images_skipped_decorative,
                "caption_cost_inr": summary.caption_cost_inr,
                "cost_per_100_images_inr": summary.cost_per_100_images_inr,
                "embedding_model": embedding_model,
            },
            indent=2,
        )
    )
    return 0


async def _run_sync(args: argparse.Namespace) -> int:
    get_settings.cache_clear()
    settings = get_settings()
    sitemap_url = args.sitemap_url or settings.crawl_sitemap_url
    if not is_local_url(sitemap_url) and not _has_real_contact_email(settings):
        print(
            "ERROR: Live sync requires a real CRAWL_CONTACT_EMAIL set in .env or environment "
            "(not the placeholder you@example.com).",
            file=sys.stderr,
        )
        return 2

    db_path = Path(args.db_path) if args.db_path else settings.kb_db_path
    images_dir = Path(args.images_dir) if args.images_dir else settings.images_dir
    embedder = FastEmbedProvider(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_dir,
    )
    try:
        outcome = await sync_knowledge_base(
            settings,
            embedder=embedder,
            sitemap_url=sitemap_url,
            db_path=db_path,
            images_dir=images_dir,
            resume=args.resume,
            revalidate_all=args.revalidate_all,
        )
    except SyncAlreadyRunningError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(outcome.model_dump_json(indent=2))
    return 1 if outcome.status == "failed" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kb", description="Task 1 Knowledge Brain CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    crawl_p = sub.add_parser("crawl", help="Discover and crawl help-center pages politely")
    crawl_p.add_argument("--limit", type=int, default=None, help="Maximum pages to queue")
    crawl_p.add_argument(
        "--dry-run", action="store_true", help="Plan and estimate without fetching"
    )
    crawl_p.add_argument(
        "--resume", action="store_true", help="Resume the latest incomplete crawl run"
    )
    crawl_p.add_argument("--sitemap-url", type=str, default=None)
    crawl_p.add_argument("--db-path", type=str, default=None)
    crawl_p.add_argument("--images-dir", type=str, default=None)
    crawl_p.add_argument("--min-delay", type=float, default=None)
    crawl_p.add_argument("--max-delay", type=float, default=None)

    status_p = sub.add_parser("status", help="Show crawl database counts and recent runs")
    status_p.add_argument("--db-path", type=str, default=None)

    index_p = sub.add_parser("index", help="Caption images, chunk articles, and build search index")
    index_p.add_argument("--db-path", type=str, default=None)
    index_p.add_argument("--embedding-model", type=str, default=None)
    index_p.add_argument("--no-captions", action="store_true")
    index_p.add_argument("--offline-fixture", action="store_true")

    sync_p = sub.add_parser("sync", help="Refresh a previously completed Knowledge Brain crawl")
    sync_p.add_argument("--sitemap-url", type=str, default=None)
    sync_p.add_argument("--db-path", type=str, default=None)
    sync_p.add_argument("--images-dir", type=str, default=None)
    sync_p.add_argument("--resume", action="store_true")
    sync_p.add_argument("--revalidate-all", action="store_true")

    eval_p = sub.add_parser("eval", help="Run Task 1 answer & routing evaluation suite")
    eval_p.add_argument("--cases", type=str, default=None, help="Optional JSONL cases path")
    eval_p.add_argument(
        "--live",
        action="store_true",
        help="Run against live Anthropic API (requires ANTHROPIC_API_KEY)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "crawl":
        return asyncio.run(_run_crawl(args))
    if args.command == "status":
        return asyncio.run(_run_status(args))
    if args.command == "index":
        return asyncio.run(_run_index(args))
    if args.command == "sync":
        return asyncio.run(_run_sync(args))
    if args.command == "eval":
        cases_path = Path(args.cases) if args.cases else None
        return asyncio.run(run_cli_eval(cases_path=cases_path, use_live=bool(args.live)))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
