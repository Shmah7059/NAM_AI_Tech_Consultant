"""Synthetic Meeting 2 regression checks for versioning, gates, and exports."""

import json
import sqlite3
import time
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.main import create_app
from app.scope.changes import Decision, MatchPlan
from tests.test_scope_pipeline import SYNTH_DIR, _make_settings, _mock_task1_client

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_followup_versioning_and_approved_formats(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, task1_client=_mock_task1_client(offline=False))
    transcript = (SYNTH_DIR / "SYNTHETIC_03_conflicting.srt").read_text(encoding="utf8")
    with TestClient(app) as client:
        response = client.post(
            "/api/runs",
            json={
                "project_name": "Synthetic followup",
                "source_filename": "SYNTHETIC_03_conflicting.srt",
                "raw_transcript": transcript,
                "provenance": "synthetic",
                "run_id": "meeting-one",
            },
        )
        assert response.status_code == 201
        base = response.json()["run"]
        ids = [item["req_id"] for item in base["extractor"]["requirements"]]
        assert len(ids) >= 5
        with sqlite3.connect(settings.scope_db_path) as db:
            estimate = json.loads(
                db.execute(
                    "SELECT estimate_json FROM scope_runs WHERE run_id = ?", ("meeting-one",)
                ).fetchone()[0]
            )
            dependent = next(item for item in estimate["items"] if item["req_id"] == ids[3])
            prerequisite = next(item for item in estimate["items"] if item["req_id"] == ids[0])
            dependency_marker = f"Depends on {prerequisite['title']}"
            dependent["dependencies"] = [dependency_marker]
            db.execute(
                "UPDATE scope_runs SET estimate_json = ? WHERE run_id = ?",
                (json.dumps(estimate), "meeting-one"),
            )
            db.commit()
        base = client.get("/api/runs/meeting-one").json()["run"]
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
                base["extractor"]["requirements"][3]["client_words"],
                "The permission rule conflicts with the requested public dashboard.",
            ]
        )
        rows = [
            Decision(kind="modified", target=ids[0], quote=meeting.splitlines()[0]),
            Decision(kind="modified", target=ids[1], quote=meeting.splitlines()[1]),
            Decision(kind="new", quote=meeting.splitlines()[2]),
            Decision(kind="new", quote=meeting.splitlines()[3]),
            Decision(kind="removed", target=ids[2], quote=meeting.splitlines()[4]),
            Decision(kind="out of scope", quote=meeting.splitlines()[5]),
            Decision(kind="unchanged", target=ids[3], quote=meeting.splitlines()[6]),
            Decision(kind="conflicting", target=ids[4], quote=meeting.splitlines()[7]),
        ]
        assert {
            kind: sum(row.kind == kind for row in rows)
            for kind in {"modified", "new", "removed", "out of scope", "unchanged", "conflicting"}
        } == {
            "modified": 2,
            "new": 2,
            "removed": 1,
            "out of scope": 1,
            "unchanged": 1,
            "conflicting": 1,
        }
        uncertain = rows[0].model_copy(update={"needs_confirmation": True})
        blocked = client.post(
            "/api/runs/meeting-one/changes",
            json={"meeting": meeting, "plan": MatchPlan(decisions=[uncertain]).model_dump()},
        )
        assert blocked.status_code == 400
        preview = client.post("/runs/meeting-one/changes/preview", data={"meeting": meeting})
        assert preview.status_code == 200
        assert "review suggested changes" in preview.text.lower()
        incremental_started = time.perf_counter()
        applied = client.post(
            "/api/runs/meeting-one/changes",
            json={
                "meeting": meeting,
                "plan": MatchPlan(decisions=rows).model_dump(),
                "actor": "consultant",
                "full_replay": False,
            },
        )
        incremental_ms = round((time.perf_counter() - incremental_started) * 1000, 3)
        assert applied.status_code == 200, applied.text
        revised = applied.json()["run"]
        replay_started = time.perf_counter()
        replayed_response = client.post(
            "/api/runs/meeting-one/changes",
            json={
                "meeting": meeting,
                "plan": MatchPlan(decisions=rows).model_dump(),
                "actor": "consultant",
                "full_replay": True,
            },
        )
        replay_ms = round((time.perf_counter() - replay_started) * 1000, 3)
        assert replayed_response.status_code == 200, replayed_response.text
        replayed = replayed_response.json()["run"]
        assert revised["run_id"] != base["run_id"]
        assert revised["approval_status"] == "draft"
        assert revised["extractor"]["change_parent"] == "meeting-one"
        current = {r["req_id"]: r for r in revised["extractor"]["requirements"]}
        assert ids[0] in current and ids[1] in current
        assert ids[2] not in current
        assert current[ids[0]]["evidence_quote"] == meeting.splitlines()[0]
        assert current[ids[3]]["title"] == base["extractor"]["requirements"][3]["title"]
        assert current[ids[4]]["title"] == base["extractor"]["requirements"][4]["title"]
        revised_estimate = {item["req_id"]: item for item in revised["estimate"]["items"]}
        assert dependency_marker not in revised_estimate[ids[3]]["dependencies"]
        assert revised_estimate[ids[3]]["req_id"] == ids[3]
        assert any(
            r["title"] == meeting.splitlines()[5] and r["is_scope_creep"] for r in current.values()
        )
        extra = revised["extractor"]["change_order_items"][0]
        assert extra["title"] == meeting.splitlines()[5]
        assert extra["hours_likely"] > 0
        assert extra["price_likely_usd"] == round(
            extra["hours_likely"] * base["hourly_rate_usd"], 2
        )
        extra_estimate = revised_estimate[extra["req_id"]]
        assert extra_estimate["in_scope"] is False
        assert extra_estimate["included"] is False
        assert extra_estimate["price_likely_usd"] == 0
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
            assert meeting.splitlines()[0] in texts[fmt]
            normalized = " ".join(texts[fmt].split())
            formula = " ".join(revised["estimate"]["totals"]["formula_summary"].split())
            assert formula in normalized
        assert client.get(f"/api/runs/{revised['run_id']}/changes/order").status_code == 200
        order = client.get(f"/api/runs/{revised['run_id']}/changes/order").text
        assert "mobile app" in order.lower()
        assert f"${extra['price_likely_usd']:.2f}" in order
        assert extra["price_likely_usd"] > 0
        types = {
            row["kind"]
            for row in client.get(f"/api/runs/{revised['run_id']}/changes").json()["decisions"]
        }
        assert types == {"modified", "new", "removed", "out of scope", "unchanged", "conflicting"}
        persisted = client.get(f"/api/runs/{revised['run_id']}").json()["run"]
        assert {item["req_id"] for item in persisted["extractor"]["requirements"]} == set(current)
        assert (
            persisted["extractor"]["change_order_items"]
            == revised["extractor"]["change_order_items"]
        )
        assert client.get("/api/runs/meeting-one/export").status_code == 200
        original = client.get("/api/runs/meeting-one").json()["run"]
        assert original["approval_status"] == "approved"
        assert original["estimate"]["totals"] == base["estimate"]["totals"]

        def usage(run_id: str) -> dict[str, int | float]:
            with sqlite3.connect(settings.llm_log_db_path) as db:
                row = db.execute(
                    "SELECT SUM(tokens_in), SUM(tokens_out), SUM(cost_inr) "
                    "FROM llm_calls WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
            return {
                "tokens_in": int(row[0] or 0),
                "tokens_out": int(row[1] or 0),
                "cost_inr": float(row[2] or 0),
            }

        comparison = {
            "provenance": "synthetic meeting and simulated FixtureScopeClient",
            "base_run_id": "meeting-one",
            "change_order": {
                "title": extra["title"],
                "hours_likely": extra["hours_likely"],
                "price_likely_usd": extra["price_likely_usd"],
                "excluded_from_base_estimate": not extra_estimate["included"],
            },
            "incremental": {
                "run_id": revised["run_id"],
                "elapsed_ms": incremental_ms,
                **usage(revised["run_id"]),
            },
            "full_replay": {
                "run_id": replayed["run_id"],
                "elapsed_ms": replay_ms,
                **usage(replayed["run_id"]),
            },
            "identical_meeting_and_plan": True,
        }
        results_dir = REPO_ROOT / "evals" / "task3" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "followup_replay_comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )
        assert (
            client.patch(
                "/api/runs/meeting-one/estimate",
                json={"hourly_rate_usd": 200, "risk_buffer_pct": 0.1, "items": []},
            ).status_code
            == 200
        )
        assert client.get("/api/runs/meeting-one").status_code == 200
