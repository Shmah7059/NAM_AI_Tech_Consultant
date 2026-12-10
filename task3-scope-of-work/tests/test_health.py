from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app


def test_health_ok_and_echoes_request_id() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health", headers={"X-Request-ID": "req-t3-001"})
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "req-t3-001"
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == "task3-scope-of-work"
        assert body["request_id"] == "req-t3-001"


def test_startup_config_rejects_bad_task1_url_or_empty_key() -> None:
    with pytest.raises(ValidationError):
        Settings(task1_api_key="   ")
    with pytest.raises(ValidationError):
        Settings(task1_base_url="ftp://bad-scheme")
