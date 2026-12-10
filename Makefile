PYTHON ?= python

.PHONY: up up-local down test eval lint seed mock-kb

up:
	docker compose up --build -d

up-local:
	$(PYTHON) scripts/local_runner.py up-local

down:
	@if command -v docker >/dev/null 2>&1; then docker compose down --remove-orphans || true; fi
	$(PYTHON) scripts/local_runner.py down

test:
	$(PYTHON) scripts/local_runner.py test

eval:
	$(PYTHON) scripts/local_runner.py eval

lint:
	$(PYTHON) scripts/local_runner.py lint

seed:
	$(PYTHON) scripts/local_runner.py seed

mock-kb:
	$(PYTHON) scripts/local_runner.py mock-kb
