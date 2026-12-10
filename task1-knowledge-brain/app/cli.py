from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from app.config import Settings, get_settings
from app.crawl.db import CrawlDatabase
from app.crawl.fetcher import PoliteFetcher
from app.crawl.runner import CrawlRunner, is_local_url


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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "crawl":
        return asyncio.run(_run_crawl(args))
    if args.command == "status":
        return asyncio.run(_run_status(args))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
