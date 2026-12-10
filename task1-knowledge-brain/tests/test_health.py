from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app


def test_health_and_v1_health_ok() -> None:
    app = create_app()
    with TestClient(app) as client:
        for path in ("/health", "/v1/health"):
            resp = client.get(path, headers={"X-Request-ID": "req-health-123"})
            assert resp.status_code == 200
            assert resp.headers["X-Request-ID"] == "req-health-123"
            body = resp.json()
            assert body["status"] == "ok"
            assert body["service"] == "task1-knowledge-brain"
            assert body["request_id"] == "req-health-123"


def test_health_generates_request_id_when_missing() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert len(resp.headers["X-Request-ID"]) > 0
        assert resp.json()["request_id"] == resp.headers["X-Request-ID"]


def test_startup_config_rejects_empty_api_key_and_bad_email() -> None:
    with pytest.raises(ValidationError):
        Settings(task1_api_key="   ")
    with pytest.raises(ValidationError):
        Settings(crawl_contact_email="not-an-email")
