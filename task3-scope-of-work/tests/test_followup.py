"""Synthetic Meeting 2 regression checks for versioning, gates, and exports."""

from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.main import create_app
from app.scope.changes import Decision, MatchPlan
from tests.test_scope_pipeline import SYNTH_DIR, _make_settings, _mock_task1_client


def test_followup_versioning_and_approved_formats(tmp_path: Path) -> None:
    app = create_app(
        settings=_make_settings(tmp_path), task1_client=_mock_task1_client(offline=False)
    )
    transcript = (SYNTH_DIR / "SYNTHETIC_01_short.txt").read_text(encoding="utf8")
    with TestClient(app) as client:
        response = client.post(
            "/api/runs",
            json={
                "project_name": "Synthetic followup",
                "source_filename": "SYNTHETIC_01_short.txt",
                "raw_transcript": transcript,
                "provenance": "synthetic",
                "run_id": "meeting-one",
            },
        )
        assert response.status_code == 201
        base = response.json()["run"]
        ids = [item["req_id"] for item in base["extractor"]["requirements"]]
        assert len(ids) >= 3
        for status in ("in_review", "approved"):
            assert (
                client.post(
                    "/api/runs/meeting-one/status",
                    json={"target_status": status, "actor": "reviewer"},
                ).status_code
                == 200
            )

        meeting = "\n".join(
            [
                "Modify the login flow to use passkeys for returning customers.",
                "Modify the export report to include a quarterly summary.",
                "Add an audit dashboard for team leads.",
                "Add a weekly digest email for account owners.",
                "Drop the old CSV export from the project.",
                "Extra request outside scope: add a mobile app.",
            ]
        )
        rows = [
            Decision(kind="modified", target=ids[0], quote=meeting.splitlines()[0]),
            Decision(kind="modified", target=ids[1], quote=meeting.splitlines()[1]),
            Decision(kind="new", quote=meeting.splitlines()[2]),
            Decision(kind="new", quote=meeting.splitlines()[3]),
            Decision(kind="removed", target=ids[2], quote=meeting.splitlines()[4]),
            Decision(kind="out of scope", quote=meeting.splitlines()[5]),
        ]
        uncertain = rows[0].model_copy(update={"needs_confirmation": True})
        blocked = client.post(
            "/api/runs/meeting-one/changes",
            json={"meeting": meeting, "plan": MatchPlan(decisions=[uncertain]).model_dump()},
        )
        assert blocked.status_code == 400
        preview = client.post("/runs/meeting-one/changes/preview", data={"meeting": meeting})
        assert preview.status_code == 200
        assert "review suggested changes" in preview.text.lower()
        applied = client.post(
            "/api/runs/meeting-one/changes",
            json={
                "meeting": meeting,
                "plan": MatchPlan(decisions=rows).model_dump(),
                "actor": "consultant",
                "full_replay": False,
            },
        )
        assert applied.status_code == 200, applied.text
        revised = applied.json()["run"]
        assert revised["run_id"] != base["run_id"]
        assert revised["approval_status"] == "draft"
        assert revised["extractor"]["change_parent"] == "meeting-one"
        current = {r["req_id"]: r for r in revised["extractor"]["requirements"]}
        assert ids[0] in current and ids[1] in current
        assert ids[2] not in current
        assert current[ids[0]]["evidence_quote"] == meeting.splitlines()[0]
        assert len([r for r in current.values() if r["is_scope_creep"]]) == 1
        assert (
            client.post(
                f"/api/runs/{revised['run_id']}/changes/preview",
                json={"meeting": "Please change the green account setup wording."},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/runs/{revised['run_id']}/status", json={"target_status": "in_review"}
            ).status_code
            == 200
        )

        for fmt in ("markdown", "pdf", "docx"):
            assert (
                client.get(f"/api/runs/{revised['run_id']}/export?format={fmt}").status_code == 403
            )
        assert (
            client.post(
                f"/api/runs/{revised['run_id']}/status",
                json={"target_status": "approved", "actor": "reviewer"},
            ).status_code
            == 200
        )
        texts: dict[str, str] = {}
        for fmt in ("markdown", "pdf", "docx"):
            result = client.get(f"/api/runs/{revised['run_id']}/export?format={fmt}&actor=reviewer")
            assert result.status_code == 200
            if fmt == "markdown":
                texts[fmt] = result.text
            elif fmt == "pdf":
                texts[fmt] = "\n".join(
                    p.extract_text() or ""
                    for p in PdfReader(__import__("io").BytesIO(result.content)).pages
                )
            else:
                doc = Document(__import__("io").BytesIO(result.content))
                texts[fmt] = "\n".join(p.text for p in doc.paragraphs)
            assert f"version {revised['proposal']['revision_number']}" in texts[fmt].lower()
            assert revised["project_name"] in texts[fmt]
            normalized = " ".join(texts[fmt].split())
            formula = " ".join(revised["estimate"]["totals"]["formula_summary"].split())
            assert formula in normalized
        assert client.get(f"/api/runs/{revised['run_id']}/changes/order").status_code == 200
        assert client.get("/api/runs/meeting-one/export").status_code == 200
        original = client.get("/api/runs/meeting-one").json()["run"]
        assert original["approval_status"] == "approved"
        assert original["estimate"]["totals"] == base["estimate"]["totals"]
        assert (
            client.patch(
                "/api/runs/meeting-one/estimate",
                json={"hourly_rate_usd": 200, "risk_buffer_pct": 0.1, "items": []},
            ).status_code
            == 200
        )
        assert client.get("/api/runs/meeting-one").status_code == 200
