from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest

from app.crawl.db import CrawlDatabase
from app.crawl.fetcher import (
    CircuitBreakerTrippedError,
    KillSwitchTriggeredError,
    PoliteFetcher,
    RobotsDisallowedError,
    RobotsPolicy,
)
from app.crawl.runner import CrawlRunner
from tests.fake_http import start_fake_server


def test_robots_longest_match_for_bd_rules() -> None:
    bd_robots = """
User-agent: *
Disallow: /support/search
Allow: /helpdesk/attachments
Disallow: /helpdesk/
Disallow: /*/hit$
"""
    policy = RobotsPolicy.parse(bd_robots, "AI-Tech-Consultant-KB/0.1")
    assert policy.is_allowed("/support/solutions/articles/123-demo") is True
    assert policy.is_allowed("/helpdesk/attachments/12186415572/pic.png") is True
    assert policy.is_allowed("/helpdesk/admin") is False
    assert policy.is_allowed("/support/search?term=foo") is False
    assert policy.is_allowed("/support/solutions/articles/123/hit") is False


async def test_fetcher_enforces_min_spacing_and_user_agent_under_concurrency() -> None:
    def handler(path: str, _headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain"}, b"User-agent: *\nAllow: /\n"
        return 200, {"Content-Type": "text/html"}, b"<html><h1>OK</h1></html>"

    srv = start_fake_server(handler)
    try:
        async with PoliteFetcher(
            contact_email="crawler-ops@example.com",
            concurrency=2,
            min_delay_s=1.5,
            max_delay_s=1.55,
        ) as fetcher:
            await asyncio.gather(
                fetcher.fetch(f"{srv.base_url}/p1"),
                fetcher.fetch(f"{srv.base_url}/p2"),
                fetcher.fetch(f"{srv.base_url}/p3"),
            )

        # Every request (including initial /robots.txt -> /p1 -> /p2 -> /p3) obeys min spacing.
        times = [r.monotonic_ts for r in srv.requests]
        assert len(times) == 4
        for idx in range(1, len(times)):
            assert times[idx] - times[idx - 1] >= 1.40
        for req in srv.requests:
            assert "crawler-ops@example.com" in req.headers.get("user-agent", "")
    finally:
        srv.stop()


async def test_fetcher_honors_retry_after_5xx_timeout_and_conditional_get() -> None:
    attempts: dict[str, int] = {"flaky": 0, "slow": 0}

    def handler(path: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain"}, b"User-agent: *\nDisallow: /private/\n"
        if path == "/flaky":
            attempts["flaky"] += 1
            if attempts["flaky"] == 1:
                return 429, {"Retry-After": "0.35"}, b"slow down"
            if attempts["flaky"] == 2:
                return 503, {}, b"unavailable"
            return 200, {"ETag": '"v1"', "Last-Modified": "Wed, 10 Dec 2026 00:00:00 GMT"}, b"ok"
        if path == "/slow":
            attempts["slow"] += 1
            if attempts["slow"] == 1:
                time.sleep(0.35)
            return 200, {}, b"recovered"
        if path == "/etag":
            if headers.get("if-none-match") == '"abc123"':
                return 304, {"ETag": '"abc123"'}, b""
            return 200, {"ETag": '"abc123"'}, b"fresh body"
        return 404, {}, b"not found"

    srv = start_fake_server(handler)
    try:
        async with PoliteFetcher(
            contact_email="qa@example.com",
            min_delay_s=0.05,
            max_delay_s=0.06,
            base_backoff_s=0.05,
            max_attempts=4,
            timeout_s=0.18,
        ) as fetcher:
            t0 = time.monotonic()
            res = await fetcher.fetch(f"{srv.base_url}/flaky")
            elapsed = time.monotonic() - t0
            assert res.status_code == 200
            assert attempts["flaky"] == 3
            assert elapsed >= 0.35

            slow_res = await fetcher.fetch(f"{srv.base_url}/slow")
            assert slow_res.text == "recovered"
            assert attempts["slow"] == 2

            first_etag = await fetcher.fetch(f"{srv.base_url}/etag")
            assert first_etag.etag == '"abc123"'
            not_mod = await fetcher.fetch(f"{srv.base_url}/etag", etag='"abc123"')
            assert not_mod.not_modified is True
            assert not_mod.status_code == 304

            with pytest.raises(RobotsDisallowedError):
                await fetcher.fetch(f"{srv.base_url}/private/secret")
    finally:
        srv.stop()


async def test_circuit_breaker_and_kill_switch_pause_and_resume(tmp_path: Path) -> None:
    def make_sitemap(base_url: str, count: int) -> bytes:
        urls = "\n".join(
            f"<url><loc>{base_url}/support/solutions/articles/{100 + i}-item</loc></url>"
            for i in range(count)
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'
        ).encode()

    fail_mode = {"fail_all": True}

    def handler(path: str, _headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain"}, b"User-agent: *\nAllow: /\n"
        if path == "/support/sitemap.xml":
            return 200, {"Content-Type": "application/xml"}, make_sitemap(srv.base_url, 10)
        if fail_mode["fail_all"]:
            return 500, {}, b"boom"
        return (
            200,
            {"Content-Type": "text/html"},
            b"<html><article id='article-body'><h1>Demo</h1><p>Body</p></article></html>",
        )

    srv = start_fake_server(handler)
    try:
        db = CrawlDatabase(tmp_path / "kb.sqlite")
        kill_file = tmp_path / "crawl.stop"

        # 1) >20% of 20 (>= 5 failures) trips circuit breaker and pauses cleanly.
        async with PoliteFetcher(
            contact_email="qa@example.com",
            concurrency=1,
            min_delay_s=0.0,
            max_delay_s=0.0,
            max_attempts=1,
            kill_switch_path=kill_file,
        ) as fetcher:
            runner = CrawlRunner(
                db=db,
                fetcher=fetcher,
                images_dir=tmp_path / "images",
                sitemap_url=f"{srv.base_url}/support/sitemap.xml",
                batch_size=40,
                batch_pause_s=0.0,
                concurrency=1,
            )
            outcome = await runner.run(limit=8)
            assert outcome.status == "paused_circuit_breaker"
            assert outcome.failed_count == 5
            assert outcome.target_limit == 8

        # 2) Fix upstream, resume -> finishes remaining without exceeding original target_limit=8.
        fail_mode["fail_all"] = False
        async with PoliteFetcher(
            contact_email="qa@example.com",
            concurrency=1,
            min_delay_s=0.0,
            max_delay_s=0.0,
            max_attempts=1,
            kill_switch_path=kill_file,
        ) as fetcher:
            runner = CrawlRunner(
                db=db,
                fetcher=fetcher,
                images_dir=tmp_path / "images",
                sitemap_url=f"{srv.base_url}/support/sitemap.xml",
                batch_size=40,
                batch_pause_s=0.0,
                concurrency=1,
            )
            resumed = await runner.run(resume=True)
            assert resumed.status == "completed"
            assert resumed.target_limit == 8
            summary = await db.get_status_summary()
            assert summary.page_counts.get("parsed") == 8

        # 3) Kill switch pauses cleanly immediately.
        kill_file.write_text("stop", encoding="utf-8")
        async with PoliteFetcher(
            contact_email="qa@example.com",
            min_delay_s=0.0,
            max_delay_s=0.0,
            kill_switch_path=kill_file,
        ) as fetcher:
            with pytest.raises(KillSwitchTriggeredError):
                await fetcher.fetch(f"{srv.base_url}/any")
    finally:
        srv.stop()


async def test_circuit_breaker_exception_raised_directly() -> None:
    def handler(path: str, _headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain"}, b"User-agent: *\nAllow: /\n"
        return 502, {}, b"bad gateway"

    srv = start_fake_server(handler)
    try:
        async with PoliteFetcher(
            contact_email="qa@example.com",
            min_delay_s=0.0,
            max_delay_s=0.0,
            max_attempts=1,
        ) as fetcher:
            for i in range(4):
                with pytest.raises(httpx.HTTPStatusError):
                    await fetcher.fetch(f"{srv.base_url}/bad-{i}")
            with pytest.raises(CircuitBreakerTrippedError):
                await fetcher.fetch(f"{srv.base_url}/bad-4")
    finally:
        srv.stop()


async def test_batch_pause_runs_between_batches(tmp_path: Path) -> None:
    def make_sitemap(base_url: str, count: int) -> bytes:
        urls = "\n".join(
            f"<url><loc>{base_url}/support/solutions/articles/{200 + i}-b</loc></url>"
            for i in range(count)
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'
        ).encode()

    def handler(path: str, _headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain"}, b"User-agent: *\nAllow: /\n"
        if path == "/support/sitemap.xml":
            return 200, {"Content-Type": "application/xml"}, make_sitemap(srv.base_url, 5)
        return (
            200,
            {"Content-Type": "text/html"},
            b"<html><article id='article-body'><h1>Batch</h1><p>Ok</p></article></html>",
        )

    srv = start_fake_server(handler)
    try:
        db = CrawlDatabase(tmp_path / "batch.sqlite")
        t0 = time.monotonic()
        async with PoliteFetcher(
            contact_email="qa@example.com",
            concurrency=1,
            min_delay_s=0.0,
            max_delay_s=0.0,
        ) as fetcher:
            runner = CrawlRunner(
                db=db,
                fetcher=fetcher,
                images_dir=tmp_path / "images",
                sitemap_url=f"{srv.base_url}/support/sitemap.xml",
                batch_size=2,
                batch_pause_s=0.2,
                concurrency=1,
            )
            outcome = await runner.run(limit=5)
        elapsed = time.monotonic() - t0
        assert outcome.status == "completed"
        assert outcome.parsed_count == 5
        # 5 items in batches of 2 => 2 inter-batch pauses (0.2s * 2 = 0.4s)
        assert elapsed >= 0.35
    finally:
        srv.stop()
