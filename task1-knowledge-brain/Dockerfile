FROM python:3.12-slim

WORKDIR /app

# Install curl for compose healthchecks and keep image minimal.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY task1-knowledge-brain/pyproject.toml /app/pyproject.toml
COPY task1-knowledge-brain/README.md /app/README.md
COPY task1-knowledge-brain/app /app/app
COPY task1-knowledge-brain/mock /app/mock

RUN pip install --no-cache-dir -e .

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
