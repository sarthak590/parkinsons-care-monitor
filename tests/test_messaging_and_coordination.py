"""Tests for Milestone 5 (Part 5B): care messaging, notifications & Care Coordination Agent."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.config import Settings
from pcm_app.core.models import (
    AIObservation,
    AuditLog,
    Notification,
    ObservationReviewStatus,
    PatientProfile,
    User,
)
from pcm_app.main import create_app


@pytest.fixture()
def comm_env(tmp_path: Path):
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


def test_messaging_notifications_and_caregiver_message_doctor_consent(comm_env) -> None:
    client, app = comm_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        alex = db.scalar(select(PatientProfile).limit(1))
        doctor = db.scalar(select(User).where(User.username == "dr.sharma"))
        caregiver = db.scalar(select(User).where(User.username == "caregiver.sam"))
        assert alex is not None and doctor is not None and caregiver is not None
        alex_ref = alex.patient_ref_id
        doctor_id = doctor.id
        caregiver_id = caregiver.id

    # 1. Caregiver WITHOUT `message_doctor` consent is blocked (403)
    _login(client, "caregiver.sam", "caregiver1234")
    assert (
        client.post(
            f"/coordination/patients/{alex_ref}/messages",
            data={"body": "Noticed mild fatigue before lunch."},
        ).status_code
        == 403
    )
    cg_locked = client.get("/caregiver")
    assert "message_doctor" in cg_locked.text
    _logout(client)

    # 2. Patient grants `message_doctor` consent
    _login(client, "patient.alex", "patient1234")
    client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "message_doctor",
            "enabled": "true",
        },
        follow_redirects=False,
    )
    _logout(client)

    # 3. Caregiver sends an observation -> Doctor & Patient receive unread notifications
    _login(client, "caregiver.sam", "caregiver1234")
    send_obs = client.post(
        f"/coordination/patients/{alex_ref}/messages",
        data={"body": "CAREGIVER_OBS_AFTERNOON_STIFFNESS"},
        follow_redirects=False,
    )
    assert send_obs.status_code == 303
    _logout(client)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        doc_notifs = list(
            db.scalars(
                select(Notification).where(
                    Notification.recipient_user_id == doctor_id,
                    Notification.is_read.is_(False),
                )
            )
        )
        assert len(doc_notifs) == 1
        doc_notif_id = doc_notifs[0].id

    # 4. Another user cannot mark the doctor's notification read (403)
    _login(client, "patient.alex", "patient1234")
    assert (
        client.post(f"/coordination/notifications/{doc_notif_id}/read").status_code == 403
    )
    _logout(client)

    # 5. Doctor sees unread notification, marks it read, and replies with an instruction
    _login(client, "dr.sharma", "doctor1234")
    doc_dash = client.get("/doctor")
    assert "CAREGIVER_OBS_AFTERNOON_STIFFNESS" in doc_dash.text
    assert (
        client.post(
            f"/coordination/notifications/{doc_notif_id}/read",
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert (
        client.post(
            f"/coordination/patients/{alex_ref}/messages",
            data={"body": "DOCTOR_REPLY_TRACK_PRE_DOSE_TIMING"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    _logout(client)

    # 6. Consented caregiver sees doctor's reply, then loses access upon consent revoke
    _login(client, "caregiver.sam", "caregiver1234")
    cg_open = client.get("/caregiver")
    assert "DOCTOR_REPLY_TRACK_PRE_DOSE_TIMING" in cg_open.text
    _logout(client)

    _login(client, "patient.alex", "patient1234")
    client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "message_doctor",
            "enabled": "false",
        },
        follow_redirects=False,
    )
    _logout(client)

    _login(client, "caregiver.sam", "caregiver1234")
    cg_revoked = client.get("/caregiver")
    assert "DOCTOR_REPLY_TRACK_PRE_DOSE_TIMING" not in cg_revoked.text
    assert (
        client.post(
            f"/coordination/patients/{alex_ref}/messages",
            data={"body": "Blocked again"},
        ).status_code
        == 403
    )


def test_care_coordination_agent_digest_and_role_boundaries(comm_env) -> None:
    client, app = comm_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        alex = db.scalar(select(PatientProfile).limit(1))
        assert alex is not None
        alex_ref = alex.patient_ref_id

    # Patient sends an update, and is blocked from invoking Care Coordination Agent
    _login(client, "patient.alex", "patient1234")
    client.post(
        f"/coordination/patients/{alex_ref}/messages",
        data={"body": "Slept better this week after consistent bedtime."},
        follow_redirects=False,
    )
    assert (
        client.post(f"/coordination/patients/{alex_ref}/care-digest").status_code == 403
    )
    _logout(client)

    # Caregiver is also blocked from invoking Care Coordination Agent
    _login(client, "caregiver.sam", "caregiver1234")
    assert (
        client.post(f"/coordination/patients/{alex_ref}/care-digest").status_code == 403
    )
    _logout(client)

    # Doctor invokes Care Coordination Agent -> creates AI draft in ai_observations
    _login(client, "dr.sharma", "doctor1234")
    resp = client.post(
        f"/coordination/patients/{alex_ref}/care-digest",
        follow_redirects=False,
    )
    assert resp.status_code == 303

    with app.state.db_manager.ClinicalSessionLocal() as db:
        obs = db.scalar(
            select(AIObservation).where(
                AIObservation.patient_ref_id == alex_ref,
                AIObservation.agent_name == "care_coordination_agent",
            )
        )
        actions = list(db.scalars(select(AuditLog.action)))
        assert obs is not None
        assert obs.observation_type == "care_coordination_digest"
        assert obs.source_type == "ai_generated"
        assert obs.review_status == ObservationReviewStatus.PENDING_REVIEW
        assert "Slept better this week" in obs.content_text
        assert "care_digest_generated" in actions
