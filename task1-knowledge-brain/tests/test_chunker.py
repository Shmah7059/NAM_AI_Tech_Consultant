from __future__ import annotations

from app.memory.chunker import ImageChunkInput, chunk_article
from app.memory.vision import ImageCaptionOutput


def test_chunker_splits_by_heading_respects_token_bounds_and_stable_ids() -> None:
    para = " ".join(["Configure member listings and directory search fields carefully."] * 30)
    markdown = (
        "# Search Setup Guide\n\n"
        f"## Section One\n\n{para}\n\n"
        f"## Section Two\n\n{para}\n\n"
        "### Deep Subheading\n\n"
        f"{para}\n"
    )
    cap = ImageCaptionOutput(
        what_it_shows="Search panel showing strict toggle",
        ui_elements_and_labels=["Strict Toggle", "Save Button"],
        visible_text="Strict Keyword Match: ON",
        steps_or_settings_shown=["Turn Strict Keyword Match ON"],
        questions_this_image_answers=[
            "How to turn on strict match?",
            "Where is the Save button?",
            "Which toggle enables strict matching?",
        ],
        is_decorative=False,
        confidence=0.95,
    )
    deco = ImageCaptionOutput(
        what_it_shows="Decorative arrow icon",
        ui_elements_and_labels=[],
        visible_text="",
        steps_or_settings_shown=[],
        questions_this_image_answers=["None?", "None?", "None?"],
        is_decorative=True,
        confidence=0.99,
    )

    chunks_first = chunk_article(
        article_id="art-777",
        page_url="https://example.invalid/articles/777",
        title="Search Setup Guide",
        category="General Settings",
        folder="Search Configuration",
        markdown=markdown,
        article_hash="sha256:v1",
        images=[
            ImageChunkInput(
                image_sha256="abc123sha",
                image_url="https://cdn.example.invalid/screen.png",
                nearest_heading="Section Two",
                paragraph_index=4,
                alt_text="Search panel screenshot",
                caption=cap,
            ),
            ImageChunkInput(
                image_sha256="deco999",
                image_url="https://cdn.example.invalid/icon.png",
                nearest_heading="Section One",
                paragraph_index=1,
                alt_text="arrow",
                caption=deco,
            ),
        ],
    )
    chunks_second = chunk_article(
        article_id="art-777",
        page_url="https://example.invalid/articles/777",
        title="Search Setup Guide",
        category="General Settings",
        folder="Search Configuration",
        markdown=markdown,
        article_hash="sha256:v1",
        images=[
            ImageChunkInput(
                image_sha256="abc123sha",
                image_url="https://cdn.example.invalid/screen.png",
                nearest_heading="Section Two",
                paragraph_index=4,
                alt_text="Search panel screenshot",
                caption=cap,
            ),
        ],
    )

    text_chunks = [c for c in chunks_first if c.chunk_type == "text"]
    image_chunks = [c for c in chunks_first if c.chunk_type == "image"]

    assert len(text_chunks) >= 3
    for tc in text_chunks:
        assert tc.text.startswith("[Search Setup Guide | General Settings > Search Configuration")
        assert tc.article_hash == "sha256:v1"
        assert 200 <= tc.token_count <= 560

    # Decorative image must be skipped; content screenshot becomes a linked type=image chunk.
    assert len(image_chunks) == 1
    ic = image_chunks[0]
    assert ic.article_id == "art-777"
    assert ic.image_ids == ["abc123sha"]
    assert ic.position == "Section Two (paragraph 4)"
    assert "Strict Keyword Match: ON" in ic.text

    # Stable deterministic chunk IDs across identical runs.
    assert [c.chunk_id for c in chunks_first] == [c.chunk_id for c in chunks_second]
