"""Tests for Milestone 2 (Part 2B): synthetic tapping signal math & end-to-end assessments."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.assessments.tapping import (
    TapEvent,
    extract_tapping_features,
    generate_synthetic_tap_stream,
)
from pcm_app.config import Settings
from pcm_app.core.models import (
    AssessmentAssignment,
    AssessmentProtocol,
    AssessmentSession,
    DerivedMeasurement,
    PatientProfile,
    User,
)
from pcm_app.main import create_app


@pytest.fixture()
def assessment_env(tmp_path: Path):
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


def _approve_and_plan_for_alex(client: TestClient, app) -> tuple[str, str, str]:
    """Helper: Doctor approves draft protocol and generates Alex's Stage 2 assignments."""
    with app.state.db_manager.ClinicalSessionLocal() as db:
        proto = db.scalar(select(AssessmentProtocol).limit(1))
        alex = db.scalar(select(PatientProfile).limit(1))
        assert proto is not None and alex is not None
        proto_id = proto.id
        alex_ref = alex.patient_ref_id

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

    with app.state.db_manager.ClinicalSessionLocal() as db:
        assignments = list(
            db.scalars(
                select(AssessmentAssignment).where(
                    AssessmentAssignment.patient_ref_id == alex_ref
                )
            )
        )
    by_mod = {asg.module_id: asg.id for asg in assignments}
    return alex_ref, by_mod["daily_checkin"], by_mod["finger_tapping"]


def test_synthetic_steady_tapping_feature_extraction() -> None:
    stream = generate_synthetic_tap_stream(
        base_interval_ms=250.0,
        duration_ms=10000.0,
        fatigue_slowdown_factor=1.0,
    )
    metrics = extract_tapping_features(stream, duration_ms=10000.0)

    assert metrics.tap_count == 41
    assert metrics.alternating_ratio == pytest.approx(1.0)
    assert metrics.iti_median_ms == pytest.approx(250.0)
    assert metrics.iti_mean_ms == pytest.approx(250.0)
    assert metrics.iti_cv == pytest.approx(0.0)
    assert metrics.quality_flag == "valid"


def test_synthetic_fatiguing_irregular_debounce_and_quality_gate() -> None:
    # Fatiguing + jittery synthetic stream
    fatiguing = generate_synthetic_tap_stream(
        base_interval_ms=200.0,
        duration_ms=20000.0,
        fatigue_slowdown_factor=1.6,
        jitter_pattern_ms=[-25.0, 35.0, -15.0, 20.0],
    )
    metrics = extract_tapping_features(fatiguing, duration_ms=20000.0)
    assert metrics.quality_flag == "valid"
    assert metrics.iti_cv > 0.1
    assert metrics.fatigue_decrement_pct < -10.0

    # Double-bounce (<30ms same target) is debounced and <6 taps triggers low_tap_count
    noisy_short = [
        TapEvent(timestamp_ms=100.0, target="left"),
        TapEvent(timestamp_ms=112.0, target="left"),  # accidental double bounce
        TapEvent(timestamp_ms=350.0, target="right"),
        TapEvent(timestamp_ms=600.0, target="left"),
    ]
    short_metrics = extract_tapping_features(noisy_short, duration_ms=20000.0)
    assert short_metrics.tap_count == 3
    assert short_metrics.quality_flag == "low_tap_count"


def test_end_to_end_patient_checkin_and_tapping_visible_to_doctor(assessment_env) -> None:
    client, app = assessment_env
    alex_ref, checkin_id, tapping_id = _approve_and_plan_for_alex(client, app)

    _login(client, "patient.alex", "patient1234")

    # 1. Patient opens and submits Daily Check-In
    assert client.get(f"/assessments/{checkin_id}").status_code == 200
    checkin_resp = client.post(
        f"/assessments/{checkin_id}/checkin",
        data={
            "medication_state": "on",
            "fatigue_score": "2",
            "sleep_quality_score": "4",
            "mobility_comfort_score": "4",
            "notes": "Feeling steady after morning dose.",
        },
    )
    assert checkin_resp.status_code == 200
    assert "Not a Diagnosis" in checkin_resp.text
    assert "fatigue_score" in checkin_resp.text

    # 2. Patient opens and submits Finger-Tapping with a synthetic tap payload
    assert client.get(f"/assessments/{tapping_id}").status_code == 200
    synth_stream = generate_synthetic_tap_stream(base_interval_ms=250.0, duration_ms=20000.0)
    payload = json.dumps([{"t": ev.timestamp_ms, "target": ev.target} for ev in synth_stream])

    tapping_resp = client.post(
        f"/assessments/{tapping_id}/tapping",
        data={
            "medication_state": "on",
            "tap_events_json": payload,
            "duration_ms": "20000",
            "input_mode": "touch",
            "notes": "Right hand seated",
        },
    )
    assert tapping_resp.status_code == 200
    assert "iti_median_ms" in tapping_resp.text
    assert "tapping_v1.0" in tapping_resp.text
    _logout(client)

    # 3. Verify database rows and Doctor visibility
    with app.state.db_manager.ClinicalSessionLocal() as db:
        sessions = list(
            db.scalars(
                select(AssessmentSession).where(AssessmentSession.patient_ref_id == alex_ref)
            )
        )
        measurements = list(
            db.scalars(
                select(DerivedMeasurement).where(DerivedMeasurement.patient_ref_id == alex_ref)
            )
        )
    assert len(sessions) == 2
    assert len(measurements) == 9  # 3 checkin metrics + 6 tapping metrics

    _login(client, "dr.sharma", "doctor1234")
    doc_detail = client.get(f"/doctor/patients/{alex_ref}")
    assert doc_detail.status_code == 200
    assert "iti_median_ms" in doc_detail.text
    assert "Feeling steady after morning dose." in doc_detail.text


def test_caregiver_assisted_assessment_enforces_consent_and_logs_assistant(assessment_env) -> None:
    client, app = assessment_env
    alex_ref, checkin_id, _tapping_id = _approve_and_plan_for_alex(client, app)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        caregiver = db.scalar(select(User).where(User.username == "caregiver.sam"))
        assert caregiver is not None
        caregiver_id = caregiver.id

    # 1. Caregiver WITHOUT `assist_assessments` consent is blocked (403)
    _login(client, "caregiver.sam", "caregiver1234")
    assert client.get(f"/assessments/{checkin_id}").status_code == 403
    assert (
        client.post(
            f"/assessments/{checkin_id}/checkin",
            data={
                "medication_state": "off",
                "fatigue_score": "4",
                "sleep_quality_score": "3",
                "mobility_comfort_score": "2",
            },
        ).status_code
        == 403
    )
    _logout(client)

    # 2. Patient grants `assist_assessments` consent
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

    # 3. Caregiver can now assist and the session records `assisted_by_caregiver_id`
    _login(client, "caregiver.sam", "caregiver1234")
    assert client.get(f"/assessments/{checkin_id}").status_code == 200
    assist_resp = client.post(
        f"/assessments/{checkin_id}/checkin",
        data={
            "medication_state": "off",
            "fatigue_score": "4",
            "sleep_quality_score": "3",
            "mobility_comfort_score": "2",
            "notes": "Helped record before afternoon dose.",
        },
    )
    assert assist_resp.status_code == 200
    _logout(client)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        sess = db.scalar(
            select(AssessmentSession).where(AssessmentSession.patient_ref_id == alex_ref)
        )
        assert sess is not None
        assert sess.assisted_by_caregiver_id == caregiver_id

    # 4. Doctor clearly sees the Caregiver Assisted tag
    _login(client, "dr.sharma", "doctor1234")
    doc_detail = client.get(f"/doctor/patients/{alex_ref}")
    assert "Caregiver Assisted" in doc_detail.text
    _logout(client)

    # 5. Patient revokes consent -> Caregiver is immediately blocked again
    _login(client, "patient.alex", "patient1234")
    client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "assist_assessments",
            "enabled": "false",
        },
        follow_redirects=False,
    )
    _logout(client)

    _login(client, "caregiver.sam", "caregiver1234")
    assert client.get(f"/assessments/{checkin_id}").status_code == 403
