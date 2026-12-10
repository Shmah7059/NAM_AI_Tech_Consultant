from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image

from app.crawl.db import CrawlDatabase
from app.crawl.fetcher import PoliteFetcher
from app.crawl.images import is_decorative_candidate, process_article_images
from app.crawl.parser import ImageCandidate
from tests.fake_http import start_fake_server


def _make_png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def test_decorative_image_heuristics() -> None:
    logo = ImageCandidate("https://cdn.example/logo.png", "Site Logo", 200, 60, "", "Top", 1)
    assert is_decorative_candidate(logo)[0] is True

    svg = ImageCandidate("https://cdn.example/diagram.svg", "Diagram", 400, 300, "", "Top", 1)
    assert is_decorative_candidate(svg)[0] is True

    small = ImageCandidate("https://cdn.example/btn.png", "Button", 24, 24, "", "Top", 1)
    assert is_decorative_candidate(small)[0] is True

    shot = ImageCandidate(
        "https://cdn.example/attachments/search-settings.png",
        "Search configuration panel",
        800,
        450,
        "fr-fic",
        "Configuring Search",
        3,
    )
    assert is_decorative_candidate(shot)[0] is False


async def test_image_download_dedupe_and_broken_image_isolation(tmp_path: Path) -> None:
    big_png = _make_png(120, 80, (20, 120, 220))
    tiny_png = _make_png(16, 16, (255, 0, 0))
    expected_sha = hashlib.sha256(big_png).hexdigest()

    def handler(path: str, _headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain"}, b"User-agent: *\nAllow: /\n"
        if path in ("/img/a.png", "/img/b.png"):
            return 200, {"Content-Type": "image/png"}, big_png
        if path == "/img/tiny.png":
            return 200, {"Content-Type": "image/png"}, tiny_png
        if path == "/img/corrupt.png":
            return 200, {"Content-Type": "image/png"}, b"not-a-valid-png"
        return 404, {"Content-Type": "text/plain"}, b"missing"

    srv = start_fake_server(handler)
    try:
        db = CrawlDatabase(tmp_path / "kb.sqlite")
        await db.init_schema()
        images_dir = tmp_path / "images"

        candidates = [
            ImageCandidate(f"{srv.base_url}/img/a.png", "Screen A", 0, 0, "", "Heading 1", 2),
            ImageCandidate(f"{srv.base_url}/img/b.png", "Screen B", 0, 0, "", "Heading 2", 4),
            ImageCandidate(
                f"{srv.base_url}/img/tiny.png", "Tiny hidden", 0, 0, "", "Heading 2", 5
            ),
            ImageCandidate(
                f"{srv.base_url}/img/corrupt.png", "Corrupt", 0, 0, "", "Heading 3", 6
            ),
            ImageCandidate(
                f"{srv.base_url}/img/broken-404.png", "Missing", 0, 0, "", "Heading 3", 7
            ),
        ]

        async with PoliteFetcher(
            contact_email="qa@example.com",
            min_delay_s=0.0,
            max_delay_s=0.0,
            max_attempts=1,
        ) as fetcher:
            saved = await process_article_images(
                article_id="art-101",
                page_url=f"{srv.base_url}/support/solutions/articles/101",
                candidates=candidates,
                fetcher=fetcher,
                db=db,
                images_dir=images_dir,
            )

        assert saved == 2
        stored_files = list(images_dir.glob("*"))
        # Identical bytes from a.png and b.png must deduplicate to a single sha256 file.
        assert [f.name for f in stored_files] == [f"{expected_sha}.png"]

        summary = await db.get_status_summary()
        assert summary.images_saved == 2
        assert summary.images_unique_sha == 1
        assert summary.images_failed == 2
    finally:
        srv.stop()
