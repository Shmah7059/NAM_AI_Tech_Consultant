# Live Review Guide

## Start and ports

On Windows, set `TEMP` and `TMP` to the warmed `data/tmp` cache, set `DATA_DIR` to `data/reviewer_seed`, and keep `ENABLE_DAILY_SYNC=false` for a review. Run `python scripts/local_runner.py up-local --verify-health`. It checks Task 1 at port 8001, Task 2 at 8002, and Task 3 at 8003, then stops them. The seeded startup and the hidden rehearsal both recorded HTTP 200 health checks for all three. A clean Git clone startup still needs a separate run.

## Task 1 — Knowledge Brain

Open `http://127.0.0.1:8001/freshness` for the snapshot and sync history, `/chat` for cited answers, and `/expert` for the review queue. Code map: `task1-knowledge-brain/app/crawl/` handles crawling; `app/memory/` stores and searches indexed chunks; `app/answer/` routes and verifies answers; `app/api/` serves the HTTP contract. Small live changes: change freshness-page wording, or adjust an isolated test's baseline guard and rerun its test.

## Task 2 — Inbox Agent

Open `http://127.0.0.1:8002/`, then use the Learning and Autonomy links. Code map: `task2-inbox-agent/src/server/` contains routes, `src/pipeline/` handles drafts and safety, `src/learning/` manages reviewed edits, and `src/autonomy/` contains send controls. Task 2 calls Task 1 through its generated HTTP client. Small live changes: adjust a versioned draft prompt, or inspect how a fixture risk threshold changes an approval decision. Never use a real recipient for the review.

## Task 3 — Meeting-to-Scope

Open `http://127.0.0.1:8003/` and submit a clearly labelled synthetic transcript. Code map: `task3-scope-of-work/app/agents/` contains the pipeline stages, `app/scope/` contains orchestration and change handling, and `app/api/routes.py` exposes the API. Task 3 checks product settings through Task 1 HTTP. Small live changes: tune the uncertain-match threshold, or edit an estimate and confirm the revised scope returns to draft approval.

## Cross-service boundary and known review limits

`contracts/task1.openapi.yaml` is the shared HTTP contract. Tasks 2 and 3 must not import Task 1 application code. Their routes call Task 1 over HTTP or its thin MCP adapter. The hidden rehearsal successfully exercised the three local APIs against the copied seed using fixture LLMs and keyword retrieval. The browser tool was unavailable, so HTTP HTML success is recorded but screenshot-level layout has not been reviewed.

Task 3 has an offline Task 1 unit fixture; do not treat that as proof of both dependent services' visible outage behavior. Re-run a dedicated Task 1 outage scenario for Task 2 and Task 3 before claiming it. Docker Compose, Make, cold-cache setup, live Claude calls, live crawl, and external security scans also remain separate checks.
