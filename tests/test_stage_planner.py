"""Tests for Milestone 2 (Part 2A): clinician protocol approval & stage-aware planner."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.clinical.planner import normalize_stage_code
from pcm_app.config import Settings
from pcm_app.core.models import (
    AssessmentAssignment,
    AssessmentProtocol,
    AuditLog,
    PatientProfile,
    ProtocolReviewStatus,
    User,
)
from pcm_app.main import create_app


@pytest.fixture()
def planner_env(tmp_path: Path):
    settings = Settings(
        pii_database_url=f"sqlite:///{tmp_path / 'patient_pii.db'}",
        clinical_database_url=f"sqlite:///{tmp_path / 'clinical.db'}",
        seed_demo_data=True,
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


def test_stage_normalization_maps_hoehn_and_yahr_labels() -> None:
    assert normalize_stage_code("Stage 1") == "HY_1"
    assert normalize_stage_code("Stage 1.5") == "HY_1_5"
    assert normalize_stage_code("Stage 2 (Demo Placeholder)") == "HY_2"
    assert normalize_stage_code("HY_5") == "HY_5"
    with pytest.raises(ValueError):
        normalize_stage_code("Unknown Stage")


def test_unapproved_draft_protocol_cannot_generate_assignments(planner_env) -> None:
    client, app = planner_env

    with app.state.db_manager.ClinicalSessionLocal() as db:
        proto = db.scalar(select(AssessmentProtocol).limit(1))
        alex = db.scalar(select(PatientProfile).limit(1))
        assert proto is not None and alex is not None
        assert proto.clinical_review_status == ProtocolReviewStatus.DRAFT
        alex_ref = alex.patient_ref_id

    _login(client, "dr.sharma", "doctor1234")
    resp = client.post(f"/doctor/patients/{alex_ref}/plan")
    assert resp.status_code == 400
    assert "No clinician-approved stage protocol is active" in resp.text

    with app.state.db_manager.ClinicalSessionLocal() as db:
        count = len(list(db.scalars(select(AssessmentAssignment))))
    assert count == 0


def test_only_doctor_can_access_or_approve_protocols(planner_env) -> None:
    client, app = planner_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        proto = db.scalar(select(AssessmentProtocol).limit(1))
        assert proto is not None
        proto_id = proto.id

    _login(client, "patient.alex", "patient1234")
    assert client.get("/doctor/protocols").status_code == 403
    assert (
        client.post(
            f"/doctor/protocols/{proto_id}/approve",
            data={"clinician_acknowledgement": "true"},
        ).status_code
        == 403
    )
    _logout(client)

    _login(client, "caregiver.sam", "caregiver1234")
    assert client.get("/doctor/protocols").status_code == 403


def test_doctor_approval_and_stage_specific_planning(planner_env) -> None:
    client, app = planner_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        proto = db.scalar(select(AssessmentProtocol).limit(1))
        alex = db.scalar(select(PatientProfile).limit(1))
        assert proto is not None and alex is not None
        proto_id = proto.id
        alex_ref = alex.patient_ref_id

    _login(client, "dr.sharma", "doctor1234")

    # Approving without explicit clinician acknowledgement is rejected
    no_ack = client.post(
        f"/doctor/protocols/{proto_id}/approve",
        data={"clinician_acknowledgement": ""},
    )
    assert no_ack.status_code == 400

    # Approving WITH acknowledgement activates the protocol
    approved = client.post(
        f"/doctor/protocols/{proto_id}/approve",
        data={"clinician_acknowledgement": "true"},
    )
    assert approved.status_code == 200
    assert "Clinician Approved (Active)" in approved.text

    # Stage 2 patient receives daily_checkin + finger_tapping + voice_phonation
    plan_resp = client.post(f"/doctor/patients/{alex_ref}/plan")
    assert plan_resp.status_code == 200
    assert "Scheduled 3 new stage-aware assessment assignment(s)." in plan_resp.text

    # Re-running planner is idempotent (no duplicate pending assignments)
    second_resp = client.post(f"/doctor/patients/{alex_ref}/plan")
    assert second_resp.status_code == 200
    assert "already pending" in second_resp.text

    # Stage 5 patient receives caregiver-required daily_checkin only (low-fatigue exclusion)
    create_s5 = client.post(
        "/doctor/patients/new",
        data={
            "full_name": "Morgan Rivera",
            "username": "patient.morgan",
            "password": "morganpass123",
            "initial_stage": "Stage 5",
        },
        follow_redirects=False,
    )
    assert create_s5.status_code == 303
    s5_ref = create_s5.headers["location"].rsplit("/", 1)[-1]

    s5_plan = client.post(f"/doctor/patients/{s5_ref}/plan")
    assert s5_plan.status_code == 200

    with app.state.db_manager.ClinicalSessionLocal() as db:
        s5_assignments = list(
            db.scalars(
                select(AssessmentAssignment).where(
                    AssessmentAssignment.patient_ref_id == s5_ref
                )
            )
        )
        actions = list(db.scalars(select(AuditLog.action)))

    assert len(s5_assignments) == 1
    assert s5_assignments[0].module_id == "daily_checkin"
    assert s5_assignments[0].caregiver_assistance_level == "required"
    assert "protocol_approved" in actions
    assert "stage_assignments_generated" in actions


def test_caregiver_sees_assignments_only_with_assist_assessments_consent(planner_env) -> None:
    client, app = planner_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        proto = db.scalar(select(AssessmentProtocol).limit(1))
        alex = db.scalar(select(PatientProfile).limit(1))
        caregiver = db.scalar(select(User).where(User.username == "caregiver.sam"))
        assert proto is not None and alex is not None and caregiver is not None
        proto_id = proto.id
        alex_ref = alex.patient_ref_id
        caregiver_id = caregiver.id

    # Doctor approves protocol & generates assignments for Alex
    _login(client, "dr.sharma", "doctor1234")
    assert (
        client.post(
            f"/doctor/protocols/{proto_id}/approve",
            data={"clinician_acknowledgement": "true"},
        ).status_code
        == 200
    )
    assert client.post(f"/doctor/patients/{alex_ref}/plan").status_code == 200
    _logout(client)

    # Patient sees their assignments immediately
    _login(client, "patient.alex", "patient1234")
    pat_page = client.get("/patient")
    assert "Touchscreen Finger-Tapping" in pat_page.text
    _logout(client)

    # Caregiver does NOT have `assist_assessments` consent yet -> assignments hidden
    _login(client, "caregiver.sam", "caregiver1234")
    cg_before = client.get("/caregiver")
    assert "Touchscreen Finger-Tapping" not in cg_before.text
    assert "assist_assessments" in cg_before.text
    _logout(client)

    # Patient grants `assist_assessments` consent
    _login(client, "patient.alex", "patient1234")
    client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "assist_assessments",
            "enabled": "true",
        },
        follow_redirects=False,
    )
    _logout(client)

    # Caregiver immediately sees assigned assessments
    _login(client, "caregiver.sam", "caregiver1234")
    cg_after = client.get("/caregiver")
    assert "Touchscreen Finger-Tapping" in cg_after.text
