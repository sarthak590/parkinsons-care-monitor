"""Tests for Milestone 5 (Part 5A): medication reminders, adherence logs & caregiver consents."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.config import Settings
from pcm_app.coordination.medications import compute_adherence_summary
from pcm_app.core.models import (
    AuditLog,
    MedicationSchedule,
    PatientProfile,
    User,
    UserRole,
)
from pcm_app.core.security import hash_password
from pcm_app.main import create_app


@pytest.fixture()
def med_env(tmp_path: Path):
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


def test_doctor_and_patient_create_reminders_and_log_adherence(med_env) -> None:
    client, app = med_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        alex = db.scalar(select(PatientProfile).limit(1))
        assert alex is not None
        alex_ref = alex.patient_ref_id

    # 1. Doctor adds Morning reminder
    _login(client, "dr.sharma", "doctor1234")
    r1 = client.post(
        f"/coordination/patients/{alex_ref}/medications",
        data={
            "medication_label": "Morning Levodopa Reminder",
            "scheduled_time_local": "08:00",
            "dose_note": "Before breakfast",
        },
        follow_redirects=False,
    )
    assert r1.status_code == 303
    _logout(client)

    # 2. Patient adds Evening reminder and logs adherence for both
    _login(client, "patient.alex", "patient1234")
    r2 = client.post(
        f"/coordination/patients/{alex_ref}/medications",
        data={
            "medication_label": "Evening Dose Reminder",
            "scheduled_time_local": "20:00",
        },
        follow_redirects=False,
    )
    assert r2.status_code == 303

    with app.state.db_manager.ClinicalSessionLocal() as db:
        schedules = list(
            db.scalars(
                select(MedicationSchedule).where(MedicationSchedule.patient_ref_id == alex_ref)
            )
        )
    assert len(schedules) == 2
    by_time = {s.scheduled_time_local: s.id for s in schedules}

    assert (
        client.post(
            f"/coordination/medications/{by_time['08:00']}/log",
            data={"adherence_status": "taken"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert (
        client.post(
            f"/coordination/medications/{by_time['20:00']}/log",
            data={"adherence_status": "delayed", "notes": "30 mins late"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    _logout(client)

    # 3. Verify adherence summary & Doctor deactivation
    with app.state.db_manager.ClinicalSessionLocal() as db:
        summary = compute_adherence_summary(db, alex_ref)
        assert summary.total_logs == 2
        assert summary.taken_count == 1
        assert summary.delayed_count == 1
        assert summary.skipped_count == 0
        assert summary.adherence_pct == pytest.approx(100.0)

    _login(client, "dr.sharma", "doctor1234")
    doc_page = client.get(f"/doctor/patients/{alex_ref}")
    assert "Morning Levodopa Reminder" in doc_page.text
    assert "taken: 1" in doc_page.text

    deact = client.post(
        f"/coordination/patients/{alex_ref}/medications/{by_time['20:00']}/deactivate",
        follow_redirects=False,
    )
    assert deact.status_code == 303

    with app.state.db_manager.ClinicalSessionLocal() as db:
        actions = list(db.scalars(select(AuditLog.action)))
    assert "medication_schedule_created" in actions
    assert "medication_adherence_logged" in actions
    assert "medication_schedule_deactivated" in actions


def test_caregiver_cannot_modify_schedules_and_respects_view_med_reminders_consent(
    med_env,
) -> None:
    client, app = med_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        alex = db.scalar(select(PatientProfile).limit(1))
        caregiver = db.scalar(select(User).where(User.username == "caregiver.sam"))
        assert alex is not None and caregiver is not None
        alex_ref = alex.patient_ref_id
        caregiver_id = caregiver.id

    # Doctor creates a reminder schedule
    _login(client, "dr.sharma", "doctor1234")
    client.post(
        f"/coordination/patients/{alex_ref}/medications",
        data={
            "medication_label": "Noon Dose Reminder",
            "scheduled_time_local": "12:00",
        },
        follow_redirects=False,
    )
    _logout(client)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        sched = db.scalar(select(MedicationSchedule).limit(1))
        assert sched is not None
        sched_id = sched.id

    # Caregiver starts with `view_med_reminders` granted:
    # - CANNOT create or deactivate schedules (403)
    # - CAN view reminders and log adherence
    _login(client, "caregiver.sam", "caregiver1234")
    assert (
        client.post(
            f"/coordination/patients/{alex_ref}/medications",
            data={"medication_label": "Unauthorized", "scheduled_time_local": "09:00"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/coordination/patients/{alex_ref}/medications/{sched_id}/deactivate"
        ).status_code
        == 403
    )

    cg_before = client.get("/caregiver")
    assert "Noon Dose Reminder" in cg_before.text
    assert (
        client.post(
            f"/coordination/medications/{sched_id}/log",
            data={"adherence_status": "taken"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    _logout(client)

    # Patient revokes `view_med_reminders` -> Caregiver loses view & logging immediately!
    _login(client, "patient.alex", "patient1234")
    client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "view_med_reminders",
            "enabled": "false",
        },
        follow_redirects=False,
    )
    _logout(client)

    _login(client, "caregiver.sam", "caregiver1234")
    cg_after = client.get("/caregiver")
    assert "Noon Dose Reminder" not in cg_after.text
    assert (
        client.post(
            f"/coordination/medications/{sched_id}/log",
            data={"adherence_status": "taken"},
        ).status_code
        == 403
    )


def test_unassigned_doctor_blocked_and_invalid_time_rejected(med_env) -> None:
    client, app = med_env
    with app.state.db_manager.ClinicalSessionLocal() as db:
        other_doc = User(
            username="dr.outside",
            display_name="Dr. Outside",
            role=UserRole.DOCTOR,
            password_hash=hash_password("outside1234"),
        )
        db.add(other_doc)
        db.commit()
        alex = db.scalar(select(PatientProfile).limit(1))
        assert alex is not None
        alex_ref = alex.patient_ref_id

    _login(client, "dr.outside", "outside1234")
    assert (
        client.post(
            f"/coordination/patients/{alex_ref}/medications",
            data={"medication_label": "Nope", "scheduled_time_local": "08:00"},
        ).status_code
        == 403
    )
    _logout(client)

    _login(client, "dr.sharma", "doctor1234")
    bad_time = client.post(
        f"/coordination/patients/{alex_ref}/medications",
        data={"medication_label": "Bad Time", "scheduled_time_local": "25:99"},
    )
    assert bad_time.status_code == 400
