"""Tests for Milestone 6 (Part 6A): personal-baseline drift detector & Monitoring Agent."""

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
    Notification,
    ObservationReviewStatus,
    PatientProfile,
    User,
)
from pcm_app.main import create_app
from pcm_app.monitoring.drift import detect_personal_baseline_shifts


@pytest.fixture()
def drift_env(tmp_path: Path):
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


def _submit_shifted_tapping_history(client: TestClient, app) -> str:
    """Create 3 baseline sessions (250ms, ON, touch) + 2 slower recent sessions (500ms, OFF)."""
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
    # 3 early baseline sessions (250ms -> 41 taps); 2 later sessions (500ms -> 21 taps, -48.8%)
    runs = [
        (250.0, "on", "touch"),
        (250.0, "on", "touch"),
        (250.0, "on", "touch"),
        (500.0, "off", "mouse"),
        (500.0, "off", "mouse"),
    ]
    for interval_ms, med_state, input_mode in runs:
        stream = generate_synthetic_tap_stream(base_interval_ms=interval_ms, duration_ms=10000.0)
        payload = json.dumps([{"t": ev.timestamp_ms, "target": ev.target} for ev in stream])
        resp = client.post(
            f"/assessments/{tapping_id}/tapping",
            data={
                "medication_state": med_state,
                "tap_events_json": payload,
                "duration_ms": "10000",
                "input_mode": input_mode,
            },
        )
        assert resp.status_code == 200
    _logout(client)
    return alex_ref


def test_deterministic_shift_detector_flags_shift_citations_and_confounders(drift_env) -> None:
    client, app = drift_env
    alex_ref = _submit_shifted_tapping_history(client, app)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        findings, checked = detect_personal_baseline_shifts(
            db, alex_ref, sensitivity_pct=20.0, recent_window=2
        )
    assert len(checked) >= 2
    by_metric = {f.metric_name: f for f in findings}
    assert "tap_count" in by_metric
    assert "iti_median_ms" in by_metric

    tap_shift = by_metric["tap_count"]
    assert tap_shift.pct_change < -40.0
    assert tap_shift.device_changed is True
    assert tap_shift.med_states_in_recent == ["off"]
    assert len(tap_shift.cited_measurement_ids) == 2

    # High doctor-chosen sensitivity (e.g. 95%) should not flag ~48.8% tap_count shift
    with app.state.db_manager.ClinicalSessionLocal() as db:
        high_thresh_findings, _ = detect_personal_baseline_shifts(
            db, alex_ref, sensitivity_pct=95.0, recent_window=2
        )
    assert all(f.metric_name != "tap_count" for f in high_thresh_findings)


def test_monitoring_agent_creates_doctor_only_draft_and_notification_never_patient_alarm(
    drift_env,
) -> None:
    client, app = drift_env
    alex_ref = _submit_shifted_tapping_history(client, app)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        doctor = db.scalar(select(User).where(User.username == "dr.sharma"))
        patient = db.scalar(select(User).where(User.username == "patient.alex"))
        caregiver = db.scalar(select(User).where(User.username == "caregiver.sam"))
        assert doctor is not None and patient is not None and caregiver is not None
        doctor_id, patient_id, caregiver_id = doctor.id, patient.id, caregiver.id

    # Non-doctors are blocked (403)
    _login(client, "patient.alex", "patient1234")
    assert (
        client.post(
            f"/doctor/patients/{alex_ref}/monitoring-check",
            data={"sensitivity_pct": "20"},
        ).status_code
        == 403
    )
    _logout(client)

    _login(client, "caregiver.sam", "caregiver1234")
    assert (
        client.post(
            f"/doctor/patients/{alex_ref}/monitoring-check",
            data={"sensitivity_pct": "20"},
        ).status_code
        == 403
    )
    _logout(client)

    # Assigned doctor runs the shift check
    _login(client, "dr.sharma", "doctor1234")
    resp = client.post(
        f"/doctor/patients/{alex_ref}/monitoring-check",
        data={"sensitivity_pct": "20"},
        follow_redirects=False,
    )
    assert resp.status_code == 303

    with app.state.db_manager.ClinicalSessionLocal() as db:
        obs = db.scalar(
            select(AIObservation).where(
                AIObservation.patient_ref_id == alex_ref,
                AIObservation.agent_name == "monitoring_agent",
            )
        )
        assert obs is not None
        assert obs.source_type == "ai_generated"
        assert obs.observation_type == "baseline_drift_check"
        assert obs.review_status == ObservationReviewStatus.PENDING_REVIEW
        assert "CONFOUNDER: device/browser changed" in obs.content_text
        assert len(json.loads(obs.cited_measurement_ids_json)) >= 2

        # ONLY the doctor receives a monitoring review notification (NEVER patient/caregiver!)
        doc_notifs = list(
            db.scalars(
                select(Notification).where(
                    Notification.recipient_user_id == doctor_id,
                    Notification.category == "monitoring_review",
                )
            )
        )
        pat_notifs = list(
            db.scalars(select(Notification).where(Notification.recipient_user_id == patient_id))
        )
        cg_notifs = list(
            db.scalars(select(Notification).where(Notification.recipient_user_id == caregiver_id))
        )
        actions = list(db.scalars(select(AuditLog.action)))

    assert len(doc_notifs) == 1
    assert pat_notifs == []
    assert cg_notifs == []
    assert "monitoring_drift_check" in actions
