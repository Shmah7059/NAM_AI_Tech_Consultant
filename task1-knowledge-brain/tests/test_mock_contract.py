from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml
from fastapi.testclient import TestClient
from openapi_core import OpenAPI
from openapi_core.testing import MockRequest, MockResponse
from openapi_spec_validator import validate as validate_openapi_spec

from mock.server import create_mock_app

REPO_ROOT = Path(__file__).resolve().parents[2]
OPENAPI_PATH = REPO_ROOT / "contracts" / "task1.openapi.yaml"
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"
API_KEY = "dev-task1-api-key"


def _assert_contract_exchange(
    spec: OpenAPI,
    client: TestClient,
    *,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    expected_status: int = 200,
    validate_req: bool = True,
) -> dict[str, Any]:
    req_headers = dict(headers or {})
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    resp = client.request(method, path, headers=req_headers, json=json_body)
    assert resp.status_code == expected_status, resp.text
    assert "x-request-id" in {k.lower() for k in resp.headers}

    openapi_req = MockRequest(
        host_url="http://localhost:8011",
        method=method.lower(),
        path=path,
        headers=req_headers,
        data=raw_body,
    )
    if validate_req:
        spec.validate_request(openapi_req)

    openapi_resp = MockResponse(
        data=resp.content,
        status_code=resp.status_code,
        headers=dict(resp.headers),
    )
    spec.validate_response(openapi_req, openapi_resp)
    return dict(resp.json())


def test_openapi_spec_and_shared_schemas_are_valid() -> None:
    raw_spec = yaml.safe_load(OPENAPI_PATH.read_text(encoding="utf-8"))
    validate_openapi_spec(raw_spec)
    for schema_name in ("citation.schema.json", "usage.schema.json", "eval_result.schema.json"):
        schema = json.loads((SCHEMAS_DIR / schema_name).read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)


def test_mock_kb_matches_openapi_contract_and_shared_schemas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TASK1_API_KEY", API_KEY)
    spec = OpenAPI.from_file_path(str(OPENAPI_PATH))
    citation_validator = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS_DIR / "citation.schema.json").read_text(encoding="utf-8"))
    )
    usage_validator = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS_DIR / "usage.schema.json").read_text(encoding="utf-8"))
    )

    auth = {"X-API-Key": API_KEY, "X-Request-ID": "req-contract-01"}

    with TestClient(create_mock_app()) as client:
        _assert_contract_exchange(spec, client, method="GET", path="/v1/health")

        asked = _assert_contract_exchange(
            spec,
            client,
            method="POST",
            path="/v1/ask",
            headers=auth,
            json_body={"question": "How do I configure search settings?"},
            expected_status=200,
        )
        assert asked["status"] == "answered"
        for citation in asked["citations"]:
            citation_validator.validate(citation)
        usage_validator.validate(asked["usage"])

        unknown = _assert_contract_exchange(
            spec,
            client,
            method="POST",
            path="/v1/ask",
            headers=auth,
            json_body={"question": "This is an unknown feature question"},
            expected_status=200,
        )
        assert unknown["status"] == "unknown"
        assert unknown["expert_task_id"] is not None

        searched = _assert_contract_exchange(
            spec,
            client,
            method="POST",
            path="/v1/search",
            headers=auth,
            json_body={"query": "search", "top_k": 3},
            expected_status=200,
        )
        assert searched["total"] >= 1

        _assert_contract_exchange(
            spec,
            client,
            method="GET",
            path="/v1/articles/art-search-settings",
            headers=auth,
            expected_status=200,
        )
        _assert_contract_exchange(
            spec,
            client,
            method="GET",
            path="/v1/articles/does-not-exist",
            headers=auth,
            expected_status=404,
        )
        _assert_contract_exchange(
            spec,
            client,
            method="GET",
            path="/v1/freshness",
            headers=auth,
            expected_status=200,
        )
        _assert_contract_exchange(
            spec,
            client,
            method="GET",
            path="/v1/expert-tasks",
            headers=auth,
            expected_status=200,
        )
        created = _assert_contract_exchange(
            spec,
            client,
            method="POST",
            path="/v1/expert-tasks",
            headers=auth,
            json_body={"question": "Does it support SSO?", "source": "api"},
            expected_status=201,
        )
        new_id = created["task"]["task_id"]
        _assert_contract_exchange(
            spec,
            client,
            method="GET",
            path=f"/v1/expert-tasks/{new_id}",
            headers=auth,
            expected_status=200,
        )
        answered_task = _assert_contract_exchange(
            spec,
            client,
            method="POST",
            path=f"/v1/expert-tasks/{new_id}/answer",
            headers=auth,
            json_body={
                "answer_markdown": "Yes, SAML SSO is configured under Settings.",
                "author": "ops@example.com",
                "publish_to_memory": True,
            },
            expected_status=200,
        )
        assert answered_task["published_chunk_id"] is not None

        # Error contract checks: 401 unauthorized + 422 validation error
        _assert_contract_exchange(
            spec,
            client,
            method="POST",
            path="/v1/search",
            headers={"X-API-Key": "wrong-key"},
            json_body={"query": "search"},
            expected_status=401,
            validate_req=False,
        )
        _assert_contract_exchange(
            spec,
            client,
            method="POST",
            path="/v1/ask",
            headers=auth,
            json_body={"question": ""},
            expected_status=422,
            validate_req=False,
        )
