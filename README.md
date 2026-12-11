# AI Tech Consultant

Three local services for a software services business. The Knowledge Brain indexes a public help center and answers with citations. The Inbox Agent drafts email replies and records human edits. Meeting-to-Scope turns transcripts into evidence-linked estimates and approval-gated proposals.

## Run locally

Requirements: Python 3.12 or later, Node.js/npm, and Windows PowerShell. In PowerShell from the repository root:

```powershell
$env:TEMP = "$PWD\data\tmp"
$env:TMP = "$PWD\data\tmp"
$env:DATA_DIR = "$PWD\data\reviewer_seed"
task1-knowledge-brain\.venv\Scripts\python.exe scripts/seed_review.py
python scripts/local_runner.py up-local --verify-health
```

The runner starts Task 1 at `http://127.0.0.1:8001`, Task 2 at `http://127.0.0.1:8002`, and Task 3 at `http://127.0.0.1:8003`. Health probes are `/health`; Task 1 also exposes `/v1/health`. Task screens are at `/freshness`, `/`, and `/` on their respective ports. Synthetic fixture inputs are under `data/reviewer_seed/`. Docker Compose and Make require Docker and Make installed.

## Demo entry points

Use the Task 1 freshness screen and cited chat, Task 2 inbox screens, then Task 3 Meeting-to-Scope screen. Open API documentation at each service’s `/docs`. See `docs/DEMO_SCRIPT.md` for the timed walkthrough.
