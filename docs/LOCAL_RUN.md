# Local Windows PowerShell & Make Guide

When GNU `make` and `docker` are installed, run standard root targets:

```bash
make up        # Docker Compose (3 services + data volume)
make up-local  # Local processes without Docker
make down      # Stop services
make test      # Run tests across all 3 tasks
make lint      # Run ruff, mypy --strict, tsc --noEmit, eslint
make eval      # Run EvalResult schema checks
make seed      # Initialize local data store
make mock-kb   # Start deterministic Task 1 mock server (port 8011)
```

## Direct Windows PowerShell Commands (No `make` Required)

From the repository root (`d:\Anti gravity\NAM TASK 1`):

```powershell
# Start all 3 services locally (Task 1 :8001, Task 2 :8002, Task 3 :8003)
python scripts/local_runner.py up-local

# Start, verify all /health endpoints, and shut down cleanly
python scripts/local_runner.py up-local --verify-health

# Start detached in background and stop later
python scripts/local_runner.py up-local --detach
python scripts/local_runner.py down

# Start deterministic Task 1 Mock Server (port 8011)
python scripts/local_runner.py mock-kb

# Run lint & strict type checks, tests, eval smoke, and seed
python scripts/local_runner.py lint
python scripts/local_runner.py test
python scripts/local_runner.py eval
python scripts/local_runner.py seed
```
