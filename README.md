# AI Tech Consultant

Three local services support a software or service business:

- **Knowledge Brain (Task 1, Python):** indexes a help center and answers with citations.
- **Inbox Agent (Task 2, strict TypeScript):** drafts customer email replies using Task 1 and records reviewed edits.
- **Meeting-to-Scope (Task 3, Python):** turns transcripts into evidence-linked requirements, estimates, and approval-gated proposals using Task 1 over HTTP.

## Start the seeded demo on Windows

Requires Python, Node.js/npm, and the task virtual environments installed. Use the warmed local model cache for embeddings:

```powershell
$env:TEMP = "$PWD\data\tmp"
$env:TMP = "$PWD\data\tmp"
$env:DATA_DIR = "$PWD\data\reviewer_seed"
$env:ENABLE_DAILY_SYNC = "false"
task1-knowledge-brain\.venv\Scripts\python.exe scripts/seed_review.py
python scripts/local_runner.py up-local --verify-health
```

Open Task 1 at `http://127.0.0.1:8001`, Task 2 at `http://127.0.0.1:8002`, and Task 3 at `http://127.0.0.1:8003`. The screens are `/freshness`, `/` (with learning and autonomy links), and `/`. Health is `/health` on each service; Task 1 also has `/v1/health`. Each API exposes `/docs`.

The seed contains synthetic email and meeting examples and a fixture Knowledge Base. It is not customer data. For a timed walkthrough, see [the demo script](docs/DEMO_SCRIPT.md). Compose/Make, live model calls, and the final video require separate setup or evidence.
