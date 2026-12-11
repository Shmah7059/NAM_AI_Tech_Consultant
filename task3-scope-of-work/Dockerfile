FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pricing.json /app/pricing.json
COPY prompts /app/prompts
COPY contracts /app/contracts

COPY task3-scope-of-work/pyproject.toml /app/task3-scope-of-work/pyproject.toml
COPY task3-scope-of-work/README.md /app/task3-scope-of-work/README.md
COPY task3-scope-of-work/transcripts /app/task3-scope-of-work/transcripts
COPY task3-scope-of-work/app /app/task3-scope-of-work/app

WORKDIR /app/task3-scope-of-work
RUN pip install --no-cache-dir -e .

EXPOSE 8003

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
