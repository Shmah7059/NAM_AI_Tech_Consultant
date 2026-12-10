from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from PIL import Image

from app.crawl.db import ImageRecord
from app.crawl.fetcher import PoliteFetcher
from app.crawl.parser import ImageCandidate

_DECORATIVE_TOKENS = (
    "logo",
    "icon",
    "avatar",
    "favicon",
    "sprite",
    "badge",
    "emoji",
    "thumbs",
    "countdown",
    "social",
    "spacer",
    "tracking",
    "pixel",
    "1x1",
)

_MIN_CONTENT_DIMENSION = 48

_FORMAT_TO_EXT = {
    "PNG": "png",
    "JPEG": "jpg",
    "JPG": "jpg",
    "WEBP": "webp",
    "GIF": "gif",
    "BMP": "bmp",
}


def is_decorative_candidate(candidate: ImageCandidate) -> tuple[bool, str | None]:
    """Identify logos, icons, avatars, SVGs, and tiny pixels using URL/alt/size heuristics."""
    url_lower = candidate.image_url.lower()
    if not url_lower or url_lower.startswith("data:image/svg"):
        return True, "svg_or_empty"

    parsed_path = urlparse(url_lower).path
    if parsed_path.endswith((".svg", ".ico")):
        return True, "vector_or_icon_ext"

    haystack = f"{url_lower} {candidate.alt_text.lower()} {candidate.css_class.lower()}"
    for token in _DECORATIVE_TOKENS:
        if token in haystack:
            return True, f"decorative_token:{token}"

    if (0 < candidate.declared_width < _MIN_CONTENT_DIMENSION) or (
        0 < candidate.declared_height < _MIN_CONTENT_DIMENSION
    ):
        return True, "declared_dimensions_too_small"

    return False, None


def _detect_image_metadata(
    content: bytes, content_type: str, image_url: str
) -> tuple[int, int, str]:
    try:
        with Image.open(BytesIO(content)) as img:
            width, height = img.size
            fmt = (img.format or "").upper()
            ext = _FORMAT_TO_EXT.get(fmt, "")
    except Exception:
        width, height, ext = 0, 0, ""

    if not ext:
        ct = content_type.lower()
        if "png" in ct:
            ext = "png"
        elif "jpeg" in ct or "jpg" in ct:
            ext = "jpg"
        elif "webp" in ct:
            ext = "webp"
        elif "gif" in ct:
            ext = "gif"
        else:
            suffix = Path(urlparse(image_url).path).suffix.lstrip(".").lower()
            ext = suffix if suffix in ("png", "jpg", "jpeg", "webp", "gif") else "bin"
    if ext == "jpeg":
        ext = "jpg"
    return width, height, ext


class ImageStore(Protocol):
    async def upsert_image(self, image: ImageRecord) -> None: ...


async def process_article_images(
    *,
    article_id: str,
    page_url: str,
    candidates: list[ImageCandidate],
    fetcher: PoliteFetcher,
    db: ImageStore,
    images_dir: Path,
) -> int:
    """Download, filter, deduplicate by SHA-256, and persist content images safely."""
    images_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0

    for candidate in candidates:
        skip, skip_reason = is_decorative_candidate(candidate)
        if skip:
            await db.upsert_image(
                ImageRecord(
                    article_id=article_id,
                    page_url=page_url,
                    image_url=candidate.image_url,
                    nearest_heading=candidate.nearest_heading,
                    paragraph_index=candidate.paragraph_index,
                    alt_text=candidate.alt_text,
                    width=candidate.declared_width,
                    height=candidate.declared_height,
                    status="skipped",
                    error=skip_reason,
                )
            )
            continue

        try:
            res = await fetcher.fetch(
                candidate.image_url,
                check_robots=True,
                track_circuit=False,
            )
            width, height, ext = _detect_image_metadata(
                res.content, res.content_type, candidate.image_url
            )
            if width == 0 or height == 0:
                await db.upsert_image(
                    ImageRecord(
                        article_id=article_id,
                        page_url=page_url,
                        image_url=candidate.image_url,
                        nearest_heading=candidate.nearest_heading,
                        paragraph_index=candidate.paragraph_index,
                        alt_text=candidate.alt_text,
                        width=0,
                        height=0,
                        status="failed",
                        error="unrecognized_or_corrupt_image_bytes",
                    )
                )
                continue

            if width < _MIN_CONTENT_DIMENSION or height < _MIN_CONTENT_DIMENSION:
                await db.upsert_image(
                    ImageRecord(
                        article_id=article_id,
                        page_url=page_url,
                        image_url=candidate.image_url,
                        nearest_heading=candidate.nearest_heading,
                        paragraph_index=candidate.paragraph_index,
                        alt_text=candidate.alt_text,
                        width=width,
                        height=height,
                        status="skipped",
                        error="decoded_dimensions_too_small",
                    )
                )
                continue

            sha = hashlib.sha256(res.content).hexdigest()
            dest = images_dir / f"{sha}.{ext}"
            if not dest.exists():
                dest.write_bytes(res.content)

            rel_or_str = str(dest)
            await db.upsert_image(
                ImageRecord(
                    article_id=article_id,
                    page_url=page_url,
                    image_url=candidate.image_url,
                    sha256=sha,
                    file_path=rel_or_str,
                    nearest_heading=candidate.nearest_heading,
                    paragraph_index=candidate.paragraph_index,
                    alt_text=candidate.alt_text,
                    width=width,
                    height=height,
                    status="saved",
                    error=None,
                )
            )
            saved_count += 1
        except Exception as exc:
            # A broken or disallowed image must never break the enclosing article crawl.
            await db.upsert_image(
                ImageRecord(
                    article_id=article_id,
                    page_url=page_url,
                    image_url=candidate.image_url,
                    nearest_heading=candidate.nearest_heading,
                    paragraph_index=candidate.paragraph_index,
                    alt_text=candidate.alt_text,
                    width=candidate.declared_width,
                    height=candidate.declared_height,
                    status="failed",
                    error=str(exc)[:500],
                )
            )

    return saved_count
