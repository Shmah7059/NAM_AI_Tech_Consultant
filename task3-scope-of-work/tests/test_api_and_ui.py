"""FastAPI API, server-enforced approval gate, and Jinja2/HTMX workflow tests for Task 3."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from tests.test_scope_pipeline import SYNTH_DIR, _make_settings, _mock_task1_client


def test_approval_gate_blocks_export_until_approved_and_recalculates_edits(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    t1_client = _mock_task1_client(offline=False)
    app = create_app(settings=settings, task1_client=t1_client)
    short_raw = (SYNTH_DIR / "SYNTHETIC_01_short.txt").read_text(encoding="utf-8")

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/runs",
            json={
                "project_name": "Artisan Approval Gate Test",
                "source_filename": "SYNTHETIC_01_short.txt",
                "raw_transcript": short_raw,
                "provenance": "synthetic",
                "run_id": "gate-run-01",
            },
        )
        assert create_resp.status_code == 201
        run_data = create_resp.json()["run"]
        assert run_data["approval_status"] == "draft"
        assert run_data["lifecycle_status"] == "completed"

        # 1. Server blocks direct export before approval via both API and UI routes.
        blocked_api = client.get("/api/runs/gate-run-01/export")
        assert blocked_api.status_code == 403
        blocked_ui = client.get("/runs/gate-run-01/export")
        assert blocked_ui.status_code == 403

        # 2. Direct jump draft -> approved is rejected with 409 Conflict.
        jump_resp = client.post(
            "/api/runs/gate-run-01/status",
            json={"target_status": "approved", "actor": "reviewer"},
        )
        assert jump_resp.status_code == 409

        # 3. Valid transition: draft -> in_review. Export still blocked with 403.
        review_resp = client.post(
            "/api/runs/gate-run-01/status",
            json={"target_status": "in_review", "actor": "consultant"},
        )
        assert review_resp.status_code == 200
        assert review_resp.json()["run"]["approval_status"] == "in_review"
        assert client.get("/api/runs/gate-run-01/export").status_code == 403

        # 4. Human edits hourly rate; approval automatically resets to draft.
        orig_items = run_data["estimate"]["items"]
        patch_resp = client.patch(
            "/api/runs/gate-run-01/estimate",
            json={
                "hourly_rate_usd": 200.0,
                "risk_buffer_pct": 0.15,
                "items": [
                    {
                        "req_id": it["req_id"],
                        "included": it["included"],
                        "hours_low": it["hours_low"],
                        "hours_likely": it["hours_likely"],
                        "hours_high": it["hours_high"],
                    }
                    for it in orig_items
                ],
                "actor": "consultant",
            },
        )
        assert patch_resp.status_code == 200
        edited_run = patch_resp.json()["run"]
        assert edited_run["approval_status"] == "draft"
        assert edited_run["estimate"]["totals"]["hourly_rate_usd"] == 200.0

        # 5. Complete draft -> in_review -> approved and verify export succeeds with 200.
        assert (
            client.post(
                "/api/runs/gate-run-01/status",
                json={"target_status": "in_review", "actor": "consultant"},
            ).status_code
            == 200
        )
        approve_resp = client.post(
            "/api/runs/gate-run-01/status",
            json={"target_status": "approved", "actor": "senior-lead"},
        )
        assert approve_resp.status_code == 200
        assert approve_resp.json()["run"]["approved_by"] == "senior-lead"

        md_export = client.get("/api/runs/gate-run-01/export")
        assert md_export.status_code == 200
        assert "APPROVED BY: senior-lead" in md_export.text
        assert "# Scope of Work & Proposal" in md_export.text

        json_export = client.get("/api/runs/gate-run-01/export?format=json")
        assert json_export.status_code == 200
        assert json_export.json()["line_refs"]

        ui_export = client.get("/runs/gate-run-01/export")
        assert ui_export.status_code == 200


def test_jinja_htmx_workflow_screens_render_without_custom_js(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    t1_client = _mock_task1_client(offline=False)
    app = create_app(settings=settings, task1_client=t1_client)
    noisy_vtt = (SYNTH_DIR / "SYNTHETIC_02_noisy.vtt").read_text(encoding="utf-8")

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "SYNTHETIC_01_short" in home.text
        assert "/static/vendor/htmx.min.js" in home.text

        post_form = client.post(
            "/ui/runs",
            data={
                "project_name": "PetCare Screen Flow",
                "provenance": "synthetic",
                "pasted_transcript": noisy_vtt,
                "simulate_interrupt_after": "",
            },
            follow_redirects=True,
        )
        assert post_form.status_code == 200
        assert "PetCare Screen Flow" in post_form.text
        assert "Hover Quote" in post_form.text
        assert "Export Locked" in post_form.text
        assert "/runs/" in str(post_form.url)

        run_id = str(post_form.url).rstrip("/").split("/")[-1]

        # HTMX answer submission returns partial cleanly
        q_resp = client.post(
            f"/ui/runs/{run_id}/questions",
            headers={"HX-Request": "true"},
            data={"answer_Q-001": "Use subtle gray cards and larger search bar."},
        )
        assert q_resp.status_code == 200
        assert "Saved clarification answers" in q_resp.text
