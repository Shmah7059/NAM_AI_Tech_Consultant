"""Create the labelled synthetic reviewer seed from checked-in task fixtures."""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK1 = ROOT / "task1-knowledge-brain"
sys.path.insert(0, str(TASK1))

from tests.fixtures.kb_sample.pack import populate_fixture_crawl_db  # noqa: E402
from app.memory.embeddings import FastEmbedProvider  # noqa: E402
from app.memory.index import MemoryIndexer  # noqa: E402


def main() -> int:
    seed = ROOT / "data" / "reviewer_seed"
    seed.mkdir(parents=True, exist_ok=True)

    async def build_kb() -> None:
        db_path = seed / "kb.sqlite"
        await populate_fixture_crawl_db(db_path=db_path, images_dir=seed / "images")
        indexer = MemoryIndexer(db_path=db_path, embedder=FastEmbedProvider())
        await indexer.index_all(run_id="reviewer-seed", include_captions=False)

    asyncio.run(build_kb())
    shutil.copy2(ROOT / "task2-inbox-agent" / "emails" / "corpus.jsonl", seed / "emails.jsonl")
    transcripts = seed / "transcripts"
    transcripts.mkdir(exist_ok=True)
    source = ROOT / "task3-scope-of-work" / "transcripts" / "synthetic"
    shutil.copy2(source / "manifest.json", transcripts / "manifest.json")
    for transcript in source.iterdir():
        if transcript.suffix.lower() in {".txt", ".vtt", ".srt"}:
            shutil.copy2(transcript, transcripts / transcript.name)
    (seed / "PROVENANCE.md").write_text(
        "# Reviewer seed provenance\n\n"
        "Synthetic fixture data only. The KB snapshot comes from the checked-in Task 1 "
        "fixture pack. Emails come from task2-inbox-agent/emails/corpus.jsonl. Meetings "
        "come from the six labelled synthetic Task 3 transcripts. No customer data or "
        "live crawl is included. Rebuild with `python scripts/seed_review.py`.\n",
        encoding="utf-8",
    )
    print(f"Created synthetic reviewer seed at {seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
