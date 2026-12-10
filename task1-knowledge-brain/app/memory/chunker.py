from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from app.memory.vision import ImageCaptionOutput

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token count matching English BPE density (~1.3x words)."""
    pieces = _TOKEN_RE.findall(text)
    if not pieces:
        return 0
    return max(1, int(len(pieces) * 1.15))


class ChunkRecord(BaseModel):
    """Self-describing indexed chunk with article version hash and image links."""

    chunk_id: str = Field(min_length=1)
    article_id: str = Field(min_length=1)
    page_url: str = Field(min_length=1)
    title: str = Field(min_length=1)
    category: str = ""
    folder: str = ""
    chunk_type: Literal["text", "image", "expert"]
    heading_path: str = ""
    snippet: str = ""
    text: str = Field(min_length=1)
    token_count: int = Field(ge=0)
    image_ids: list[str] = Field(default_factory=list)
    image_url: str | None = None
    position: str = ""
    article_hash: str = ""
    status: Literal["active", "removed"] = "active"


@dataclass(frozen=True)
class _Section:
    heading_path: str
    body_blocks: list[str]


@dataclass(frozen=True)
class ImageChunkInput:
    """Metadata joining a saved image file and its structured vision caption."""

    image_sha256: str
    image_url: str
    nearest_heading: str
    paragraph_index: int
    alt_text: str
    caption: ImageCaptionOutput


def stable_chunk_id(*parts: str) -> str:
    """Build deterministic chunk ID stable across identical article versions."""
    joined = "|".join(parts)
    return f"chk_{hashlib.sha256(joined.encode('utf-8')).hexdigest()[:16]}"


def _breadcrumb_prefix(*, title: str, category: str, folder: str, heading_path: str) -> str:
    hierarchy = " > ".join(p for p in (category.strip(), folder.strip()) if p)
    parts = [title.strip()]
    if hierarchy:
        parts.append(hierarchy)
    if heading_path.strip() and heading_path.strip() != title.strip():
        parts.append(heading_path.strip())
    return "[" + " | ".join(parts) + "]"


def _split_markdown_sections(markdown: str, *, article_title: str) -> list[_Section]:
    lines = markdown.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[_Section] = []
    cur_blocks: list[str] = []
    cur_para_lines: list[str] = []

    def flush_para() -> None:
        if cur_para_lines:
            text = "\n".join(cur_para_lines).strip()
            if text:
                cur_blocks.append(text)
            cur_para_lines.clear()

    def current_heading_path() -> str:
        if not heading_stack:
            return article_title
        return " > ".join(h for _, h in heading_stack)

    def flush_section() -> None:
        flush_para()
        if cur_blocks:
            sections.append(
                _Section(heading_path=current_heading_path(), body_blocks=list(cur_blocks))
            )
            cur_blocks.clear()

    in_code_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            cur_para_lines.append(line)
            continue

        if not in_code_fence:
            m = _HEADING_RE.match(line)
            if m:
                flush_section()
                level = len(m.group(1))
                heading_txt = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_txt))
                continue

        if not stripped and not in_code_fence:
            flush_para()
        else:
            cur_para_lines.append(line)

    flush_section()
    return sections


def _split_oversized_block(block: str, max_tokens: int) -> list[str]:
    if estimate_tokens(block) <= max_tokens:
        return [block]
    sentences = re.split(r"(?<=[.!?])\s+|\n+", block)
    parts: list[str] = []
    buf: list[str] = []
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        candidate = " ".join([*buf, s]) if buf else s
        if buf and estimate_tokens(candidate) > max_tokens:
            parts.append(" ".join(buf))
            buf = [s]
        else:
            buf.append(s)
    if buf:
        parts.append(" ".join(buf))
    return parts or [block]


def chunk_article(
    *,
    article_id: str,
    page_url: str,
    title: str,
    category: str,
    folder: str,
    markdown: str,
    article_hash: str,
    images: list[ImageChunkInput] | None = None,
    min_tokens: int = 300,
    max_tokens: int = 500,
    status: Literal["active", "removed"] = "active",
) -> list[ChunkRecord]:
    """Split article Markdown by heading into 300-500 token chunks plus image caption chunks."""
    sections = _split_markdown_sections(markdown, article_title=title)
    if not sections and markdown.strip():
        sections = [_Section(heading_path=title, body_blocks=[markdown.strip()])]

    # Build raw heading-grouped segments targeting min_tokens..max_tokens
    raw_segments: list[tuple[str, str]] = []
    acc_heading = ""
    acc_blocks: list[str] = []
    acc_tokens = 0

    for sec in sections:
        expanded_blocks: list[str] = []
        for blk in sec.body_blocks:
            expanded_blocks.extend(_split_oversized_block(blk, max_tokens=max_tokens - 30))

        for blk in expanded_blocks:
            blk_tokens = estimate_tokens(blk)
            if not acc_blocks:
                acc_heading = sec.heading_path
                acc_blocks = [blk]
                acc_tokens = blk_tokens
                continue

            same_heading = acc_heading == sec.heading_path
            can_merge_small = acc_tokens < min_tokens and (acc_tokens + blk_tokens) <= max_tokens
            if (same_heading and (acc_tokens + blk_tokens) <= max_tokens) or can_merge_small:
                acc_blocks.append(blk)
                acc_tokens += blk_tokens
                if not same_heading:
                    acc_heading = sec.heading_path
            else:
                raw_segments.append((acc_heading, "\n\n".join(acc_blocks)))
                acc_heading = sec.heading_path
                acc_blocks = [blk]
                acc_tokens = blk_tokens

    if acc_blocks:
        raw_segments.append((acc_heading, "\n\n".join(acc_blocks)))

    chunks: list[ChunkRecord] = []
    for ordinal, (heading_path, body) in enumerate(raw_segments):
        prefix = _breadcrumb_prefix(
            title=title,
            category=category,
            folder=folder,
            heading_path=heading_path,
        )
        full_text = f"{prefix}\n{body}"
        snippet = body[:260].replace("\n", " ").strip()
        chunks.append(
            ChunkRecord(
                chunk_id=stable_chunk_id(article_id, "text", str(ordinal), heading_path),
                article_id=article_id,
                page_url=page_url,
                title=title,
                category=category,
                folder=folder,
                chunk_type="text",
                heading_path=heading_path,
                snippet=snippet,
                text=full_text,
                token_count=estimate_tokens(full_text),
                image_ids=[],
                image_url=None,
                position=heading_path,
                article_hash=article_hash,
                status=status,
            )
        )

    # Emit one dedicated type=image chunk per non-decorative captioned image.
    for img_idx, img in enumerate(images or []):
        if img.caption.is_decorative:
            continue
        pos = f"{img.nearest_heading} (paragraph {img.paragraph_index})"
        prefix = _breadcrumb_prefix(
            title=title,
            category=category,
            folder=folder,
            heading_path=f"Screenshot: {img.nearest_heading}",
        )
        lines = [
            prefix,
            f"Image Summary: {img.caption.what_it_shows}",
        ]
        if img.caption.ui_elements_and_labels:
            lines.append("UI Labels: " + ", ".join(img.caption.ui_elements_and_labels))
        if img.caption.visible_text:
            lines.append(f"Visible Text: {img.caption.visible_text}")
        if img.caption.steps_or_settings_shown:
            lines.append("Steps/Settings: " + "; ".join(img.caption.steps_or_settings_shown))
        if img.caption.questions_this_image_answers:
            lines.append(
                "Answers Questions: " + " | ".join(img.caption.questions_this_image_answers)
            )
        if img.alt_text:
            lines.append(f"Alt Text: {img.alt_text}")

        img_text = "\n".join(lines)
        chunks.append(
            ChunkRecord(
                chunk_id=stable_chunk_id(
                    article_id,
                    "image",
                    img.image_sha256,
                    str(img.paragraph_index),
                    str(img_idx),
                ),
                article_id=article_id,
                page_url=page_url,
                title=title,
                category=category,
                folder=folder,
                chunk_type="image",
                heading_path=img.nearest_heading,
                snippet=img.caption.what_it_shows[:260],
                text=img_text,
                token_count=estimate_tokens(img_text),
                image_ids=[img.image_sha256],
                image_url=img.image_url,
                position=pos,
                article_hash=article_hash,
                status=status,
            )
        )

    return chunks
