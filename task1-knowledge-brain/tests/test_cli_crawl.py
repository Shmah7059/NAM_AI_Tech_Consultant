from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from tests.fake_http import start_fake_server


def _build_article_html(idx: int) -> bytes:
    return (
        "<!DOCTYPE html><html><head><title>Article " + str(idx) + "</title></head><body>"
        '<div class="breadcrumb">'
        '<a href="/support/solutions">Solution home</a>'
        '<a href="/support/solutions/100">Section: Setup</a>'
        '<a href="/support/solutions/folders/200">Initial Config</a>'
        f'<a href="/support/solutions/articles/{1000 + idx}-art-{idx}">Article {idx}</a>'
        "</div>"
        '<article id="article-body">'
        f'<h1 class="post-title">Article {idx}</h1>'
        f"<p>Guide body for article {idx}.</p>"
        "</article></body></html>"
    ).encode("utf-8")


def test_cli_dry_run_and_subprocess_kill_resume_retains_limit(tmp_path: Path) -> None:
    def make_sitemap(base_url: str, count: int) -> bytes:
        urls = "\n".join(
            f"<url><loc>{base_url}/support/solutions/articles/{1000 + i}-art-{i}</loc>"
            "<lastmod>2026-12-01T00:00:00Z</lastmod></url>"
            for i in range(count)
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'
        ).encode()

    slow_after_two = {"enabled": True}

    def handler(path: str, _headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain"}, b"User-agent: *\nAllow: /\n"
        if path == "/support/sitemap.xml":
            return 200, {"Content-Type": "application/xml"}, make_sitemap(srv.base_url, 10)
        if path.startswith("/support/solutions/articles/"):
            slug_part = path.rsplit("/", 1)[-1]
            num = int(slug_part.split("-", 1)[0]) - 1000
            # Let the first 2 articles complete fast, then stall long enough to kill mid-crawl.
            if slow_after_two["enabled"] and num >= 2:
                time.sleep(0.5)
            return 200, {"Content-Type": "text/html"}, _build_article_html(num)
        return 404, {}, b"not found"

    srv = start_fake_server(handler)
    db_path = tmp_path / "kb.sqlite"
    images_dir = tmp_path / "images"
    task1_dir = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["DATA_DIR"] = str(tmp_path)
    env["CRAWL_CONTACT_EMAIL"] = "qa-runner@example.com"
    env["CRAWL_CONCURRENCY"] = "1"
    env["CRAWL_BATCH_PAUSE_S"] = "0.0"

    try:
        # 1) Dry-run must not persist pages to SQLite.
        dry = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.cli",
                "crawl",
                "--limit",
                "6",
                "--dry-run",
                "--sitemap-url",
                f"{srv.base_url}/support/sitemap.xml",
                "--db-path",
                str(db_path),
                "--images-dir",
                str(images_dir),
                "--min-delay",
                "0.0",
                "--max-delay",
                "0.0",
            ],
            cwd=str(task1_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, dry.stderr
        dry_json = json.loads(dry.stdout[dry.stdout.find("{") :])
        assert dry_json["status"] == "dry_run"
        assert len(dry_json["planned_urls"]) == 6
        if db_path.exists():
            with closing(sqlite3.connect(db_path)) as conn:
                cnt = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
                assert cnt == 0

        # 2) Start real subprocess crawl (--limit 6), wait until >= 2 parsed, then kill mid-crawl!
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "app.cli",
                "crawl",
                "--limit",
                "6",
                "--sitemap-url",
                f"{srv.base_url}/support/sitemap.xml",
                "--db-path",
                str(db_path),
                "--images-dir",
                str(images_dir),
                "--min-delay",
                "0.0",
                "--max-delay",
                "0.0",
            ],
            cwd=str(task1_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        deadline = time.monotonic() + 15.0
        parsed_mid = 0
        while time.monotonic() < deadline:
            if db_path.exists():
                try:
                    with closing(sqlite3.connect(db_path)) as conn:
                        row = conn.execute(
                            "SELECT COUNT(*) FROM pages WHERE status = 'parsed'"
                        ).fetchone()
                        parsed_mid = int(row[0]) if row else 0
                except sqlite3.OperationalError:
                    pass
            if parsed_mid >= 2:
                break
            time.sleep(0.1)

        assert parsed_mid >= 2
        proc.kill()
        proc.wait(timeout=5.0)

        with closing(sqlite3.connect(db_path)) as conn:
            parsed_after_kill = conn.execute(
                "SELECT url FROM pages WHERE status = 'parsed'"
            ).fetchall()
            already_parsed_paths = {row[0].replace(srv.base_url, "") for row in parsed_after_kill}
            assert 2 <= len(already_parsed_paths) < 6

        # 3) Disable slow delay, clear request log, and run `kb crawl --resume` WITHOUT --limit.
        slow_after_two["enabled"] = False
        with srv.lock:
            srv.requests.clear()

        resumed = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.cli",
                "crawl",
                "--resume",
                "--db-path",
                str(db_path),
                "--images-dir",
                str(images_dir),
                "--min-delay",
                "0.0",
                "--max-delay",
                "0.0",
            ],
            cwd=str(task1_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert resumed.returncode == 0, resumed.stderr
        resumed_json = json.loads(resumed.stdout[resumed.stdout.find("{") :])
        assert resumed_json["status"] == "completed"
        # Retains original limit=6 rather than crawling all 10 sitemap URLs or resetting to 6 more.
        assert resumed_json["target_limit"] == 6
        assert resumed_json["parsed_count"] == 6

        # Already-parsed pages must NOT have been re-fetched from the fake server!
        fetched_after_resume = set(srv.count_paths("/support/solutions/articles/"))
        assert already_parsed_paths.isdisjoint(fetched_after_resume)
        assert len(fetched_after_resume) == 6 - len(already_parsed_paths)

        # 4) Verify `kb status` output reflects exact counts.
        status_proc = subprocess.run(
            [sys.executable, "-m", "app.cli", "status", "--db-path", str(db_path)],
            cwd=str(task1_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert status_proc.returncode == 0, status_proc.stderr
        status_json = json.loads(status_proc.stdout)
        assert status_json["page_counts"]["parsed"] == 6
    finally:
        srv.stop()
