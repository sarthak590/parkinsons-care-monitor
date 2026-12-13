"""Tests for Milestone 4 (Part 4B): Reporting Agent, Guidance Agent & clinical isolation."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.assessments.tapping import generate_synthetic_tap_stream
from pcm_app.config import Settings
from pcm_app.core.models import (
    AIObservation,
    AssessmentAssignment,
    AssessmentProtocol,
    AuditLog,
    ClinicalNote,
    ObservationReviewStatus,
    PatientProfile,
    User,
    UserRole,
)
from pcm_app.core.security import hash_password
from pcm_app.main import create_app


@pytest.fixture()
def agent_env(tmp_path: Path):
    settings = Settings(
        pii_database_url=f"sqlite:///{tmp_path / 'patient_pii.db'}",
        clinical_database_url=f"sqlite:///{tmp_path / 'clinical.db'}",
        seed_demo_data=True,
        llm_provider="mock",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, app


def _login(client: TestClient, username: str, password: str) -> None:
    resp = client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=False,
    )
    assert resp.status_code == 303


def _logout(client: TestClient) -> None:
    resp = client.post("/logout", follow_redirects=False)
    assert resp.status_code == 303


def _prepare_patient_with_tapping_session(client: TestClient, app) -> tuple[str, str]:
    with app.state.db_manager.ClinicalSessionLocal() as db:
        proto = db.scalar(select(AssessmentProtocol).limit(1))
        alex = db.scalar(select(PatientProfile).limit(1))
        assert proto is not None and alex is not None
        proto_id = proto.id
        alex_ref = alex.patient_ref_id

    _login(client, "dr.sharma", "doctor1234")
    client.post(
        f"/doctor/protocols/{proto_id}/approve",
        data={"clinician_acknowledgement": "true"},
    )
    client.post(f"/doctor/patients/{alex_ref}/plan")
    _logout(client)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        asg = db.scalar(
            select(AssessmentAssignment).where(
                AssessmentAssignment.patient_ref_id == alex_ref,
                AssessmentAssignment.module_id == "finger_tapping",
            )
        )
        assert asg is not None
        tapping_id = asg.id

    _login(client, "patient.alex", "patient1234")
    stream = generate_synthetic_tap_stream(base_interval_ms=250.0, duration_ms=10000.0)
    payload = json.dumps([{"t": ev.timestamp_ms, "target": ev.target} for ev in stream])
    client.post(
        f"/assessments/{tapping_id}/tapping",
        data={
            "medication_state": "on",
            "tap_events_json": payload,
            "duration_ms": "10000",
            "notes": "Morning session felt steady.",
        },
    )
    _logout(client)
    return alex_ref, tapping_id


def test_doctor_generates_and_acknowledges_citation_backed_ai_summary(agent_env) -> None:
    client, app = agent_env
    alex_ref, _tapping_id = _prepare_patient_with_tapping_session(client, app)

    _login(client, "dr.sharma", "doctor1234")

    gen_resp = client.post(
        f"/doctor/patients/{alex_ref}/ai-summary",
        follow_redirects=False,
    )
    assert gen_resp.status_code == 303

    with app.state.db_manager.ClinicalSessionLocal() as db:
        obs = db.scalar(select(AIObservation).where(AIObservation.patient_ref_id == alex_ref))
        clin_notes = list(
            db.scalars(select(ClinicalNote).where(ClinicalNote.patient_ref_id == alex_ref))
        )
        assert obs is not None
        assert obs.source_type == "ai_generated"
        assert obs.review_status == ObservationReviewStatus.PENDING_REVIEW
        cited = json.loads(obs.cited_measurement_ids_json)
        assert len(cited) >= 6  # grounded in actual tapping DerivedMeasurement IDs
        assert clin_notes == []  # AI NEVER writes to clinical_notes
        obs_id = obs.id

    # Doctor page renders the AI draft clearly marked as unconfirmed
    detail = client.get(f"/doctor/patients/{alex_ref}")
    assert "AI-Generated" in detail.text
    assert "Not Clinically Confirmed" in detail.text
    assert "Acknowledge Draft" in detail.text

    # Doctor acknowledges the draft
    rev_resp = client.post(
        f"/doctor/patients/{alex_ref}/ai-observations/{obs_id}/review",
        data={"decision": "acknowledged"},
        follow_redirects=False,
    )
    assert rev_resp.status_code == 303

    with app.state.db_manager.ClinicalSessionLocal() as db:
        refreshed = db.get(AIObservation, obs_id)
        actions = list(db.scalars(select(AuditLog.action)))
        assert refreshed is not None
        assert refreshed.review_status == ObservationReviewStatus.ACKNOWLEDGED
        assert refreshed.reviewed_by_doctor_id is not None
        assert "ai_summary_generated" in actions
        assert "ai_observation_reviewed" in actions


def test_ai_observations_never_leak_to_patient_or_caregiver_and_role_guards_hold(
    agent_env,
) -> None:
    client, app = agent_env
    alex_ref, _tapping_id = _prepare_patient_with_tapping_session(client, app)

    # Doctor generates AI draft
    _login(client, "dr.sharma", "doctor1234")
    client.post(f"/doctor/patients/{alex_ref}/ai-summary", follow_redirects=False)
    _logout(client)

    # Patient cannot generate AI summaries and NEVER sees AI drafts in /patient
    _login(client, "patient.alex", "patient1234")
    assert client.post(f"/doctor/patients/{alex_ref}/ai-summary").status_code == 403
    pat_page = client.get("/patient")
    assert "AI-Generated Draft Summary" not in pat_page.text
    _logout(client)

    # Caregiver cannot generate AI summaries and NEVER sees AI drafts in /caregiver
    _login(client, "caregiver.sam", "caregiver1234")
    assert client.post(f"/doctor/patients/{alex_ref}/ai-summary").status_code == 403
    cg_page = client.get("/caregiver")
    assert "AI-Generated Draft Summary" not in cg_page.text
    _logout(client)

    # Unassigned doctor is blocked with 403
    with app.state.db_manager.ClinicalSessionLocal() as db:
        other_doc = User(
            username="dr.unassigned",
            display_name="Dr. Unassigned",
            role=UserRole.DOCTOR,
            password_hash=hash_password("unassigned123"),
        )
        db.add(other_doc)
        db.commit()

    _login(client, "dr.unassigned", "unassigned123")
    assert client.post(f"/doctor/patients/{alex_ref}/ai-summary").status_code == 403


def test_assessment_guidance_adapts_to_low_quality_and_handles_offline_ollama(
    tmp_path: Path,
) -> None:
    # Point to an unused localhost port to prove Guidance Agent falls back cleanly if Ollama is off
    settings = Settings(
        pii_database_url=f"sqlite:///{tmp_path / 'patient_pii.db'}",
        clinical_database_url=f"sqlite:///{tmp_path / 'clinical.db'}",
        seed_demo_data=True,
        llm_provider="ollama",
        ollama_base_url="http://127.0.0.1:19998",
        ollama_model="llama3.2",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        alex_ref, tapping_id = _prepare_patient_with_tapping_session(client, app)

        # Submit a low-quality tapping session (<6 taps)
        _login(client, "patient.alex", "patient1234")
        low_payload = json.dumps([{"t": 100.0, "target": "left"}, {"t": 350.0, "target": "right"}])
        client.post(
            f"/assessments/{tapping_id}/tapping",
            data={
                "medication_state": "off",
                "tap_events_json": low_payload,
                "duration_ms": "10000",
            },
        )

        # Opening the assessment page must still succeed (200) via deterministic fallback
        # AND show the tailored capture-quality coaching tip!
        page = client.get(f"/assessments/{tapping_id}")
        assert page.status_code == 200
        assert "Step-by-Step Setup Helper" in page.text
        assert "deterministic_fallback" in page.text
        assert "Tip from your last session" in page.text
        assert alex_ref  # keep ref used
