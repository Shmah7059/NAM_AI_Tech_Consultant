# Live review guide

## Task 1 — Knowledge Brain

The Python FastAPI service crawls a public help center, stores parsed articles and images, indexes text and captions, and answers with citations. Main files are `task1-knowledge-brain/app/main.py`, `app/crawl/`, `app/memory/`, and `app/answer/`. Review `/freshness`, search, and answer routes. Small changes: change the freshness page wording; adjust the minimum baseline guard in local settings and test it against an isolated database.

## Task 2 — Inbox Agent

The strict TypeScript service receives email events, asks Task 1 for cited knowledge, drafts responses, stores edits, and controls send behavior. Main files are `task2-inbox-agent/src/`, its tests, and `task2-inbox-agent/emails/corpus.jsonl`. Review the inbox, lesson review, and autonomy screens. Small changes: adjust draft tone in a versioned prompt; change a risk threshold in a fixture and inspect the approval behavior.

## Task 3 — Meeting-to-Scope

The Python service parses transcripts into evidence-linked requirements, checks settings through Task 1 HTTP, estimates effort, and routes proposals through approval. Main files are `task3-scope-of-work/app/agents/`, `app/scope/`, `app/api/routes.py`, and `app/ui/`. Review a synthetic scope and follow-up change plan. Small changes: tune the matching threshold in `app/scope/changes.py`; edit an estimate and confirm it creates a draft that must be approved again.

## Shared integration

The HTTP contract is in `contracts/`. Start the Windows stack with `python scripts/local_runner.py up-local --verify-health` after configuring `TEMP` and `TMP` to the warmed `data/tmp` cache. Task 2 and Task 3 use Task 1 over HTTP. The local checks verified health and the test suite contains API-only integration coverage. A fresh-checkout startup and Task 1 outage behavior across both dependent task UIs still require a dedicated walkthrough. Docker Compose and Make are unverified on this host.
