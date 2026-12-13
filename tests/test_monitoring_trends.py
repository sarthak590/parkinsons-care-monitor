"""Tests for Milestone 3 (Part 3A): personal baselines, SVG trends, and clinical notes."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.assessments.tapping import generate_synthetic_tap_stream
from pcm_app.config import Settings
from pcm_app.core.models import (
    AssessmentAssignment,
    AssessmentProtocol,
    PatientBaseline,
    PatientProfile,
    User,
    UserRole,
)
from pcm_app.core.security import hash_password
from pcm_app.main import create_app
from pcm_app.monitoring.charts import TrendPoint, render_trend_svg
from pcm_app.monitoring.service import build_patient_trend_views


@pytest.fixture()
def monitoring_env(tmp_path: Path):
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


def _setup_alex_tapping_assignment(client: TestClient, app) -> tuple[str, str]:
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
        return alex_ref, asg.id


def test_svg_chart_renders_cleanly_for_empty_single_and_multi_point_series() -> None:
    empty_svg = render_trend_svg(title="Tap Count", unit="taps", points=[])
    assert "<svg" in empty_svg
    assert "No valid sessions recorded yet" in empty_svg

    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    one_pt = [
        TrendPoint(
            recorded_at=t0,
            value=75.0,
            unit="taps",
            medication_state="on",
            quality_flag="valid",
            assisted=False,
            device_metadata="touch",
        )
    ]
    single_svg = render_trend_svg(title="Tap Count", unit="taps", points=one_pt)
    assert "<svg" in single_svg
    assert "<circle" in single_svg

    multi_pts = one_pt + [
        TrendPoint(
            recorded_at=t0 + timedelta(days=2),
            value=62.0,
            unit="taps",
            medication_state="off",
            quality_flag="valid",
            assisted=True,
            device_metadata="touch",
        )
    ]
    multi_svg = render_trend_svg(
        title="Tap Count",
        unit="taps",
        points=multi_pts,
        baseline_median=70.0,
    )
    assert "<polyline" in multi_svg
    assert "Personal Baseline: 70.0" in multi_svg
    assert "Med ON" in multi_svg
    assert "Med OFF" in multi_svg


def test_personal_baseline_excludes_low_quality_sessions_and_detects_device_change(
    monitoring_env,
) -> None:
    client, app = monitoring_env
    alex_ref, tapping_id = _setup_alex_tapping_assignment(client, app)

    _login(client, "patient.alex", "patient1234")

    # Submit 3 valid sessions with intervals 250ms, 250ms, 500ms
    # (tap counts over 10s = 41, 41, 21 -> personal baseline median = 41.0)
    for interval_ms, med_state, input_mode in [
        (250.0, "on", "touch"),
        (250.0, "on", "touch"),
        (500.0, "off", "mouse"),  # different device/input mode
    ]:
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

    # Submit 1 low-quality session (only 2 taps -> must be EXCLUDED from baseline)
    low_q_payload = json.dumps([{"t": 100.0, "target": "left"}, {"t": 400.0, "target": "right"}])
    low_resp = client.post(
        f"/assessments/{tapping_id}/tapping",
        data={
            "medication_state": "unsure",
            "tap_events_json": low_q_payload,
            "duration_ms": "10000",
            "input_mode": "touch",
        },
    )
    assert low_resp.status_code == 200
    _logout(client)

    with app.state.db_manager.ClinicalSessionLocal() as db:
        baseline = db.scalar(
            select(PatientBaseline).where(
                PatientBaseline.patient_ref_id == alex_ref,
                PatientBaseline.metric_name == "tap_count",
            )
        )
        assert baseline is not None
        assert baseline.sample_count == 3
        assert baseline.baseline_median == pytest.approx(41.0)

        trends = build_patient_trend_views(db, alex_ref)
        tap_trend = next(t for t in trends if t.metric_name == "tap_count")
        assert tap_trend.point_count == 3  # excluded low_tap_count session!
        assert tap_trend.device_changed is True
        assert "-48.8% vs. personal baseline" in tap_trend.descriptive_delta
        assert "<svg" in tap_trend.svg_markup

    # Doctor page displays chart, baseline, and device-change note
    _login(client, "dr.sharma", "doctor1234")
    doc_page = client.get(f"/doctor/patients/{alex_ref}")
    assert doc_page.status_code == 200
    assert "Personal Baseline: 41.0" in doc_page.text
    assert "Device/browser change detected" in doc_page.text


def test_clinical_notes_private_vs_shared_and_caregiver_view_progress_consent(
    monitoring_env,
) -> None:
    client, app = monitoring_env

    with app.state.db_manager.ClinicalSessionLocal() as db:
        alex = db.scalar(select(PatientProfile).limit(1))
        caregiver = db.scalar(select(User).where(User.username == "caregiver.sam"))
        assert alex is not None and caregiver is not None
        alex_ref = alex.patient_ref_id
        caregiver_id = caregiver.id

    # Doctor adds 1 private note and 1 shared instruction
    _login(client, "dr.sharma", "doctor1234")
    assert (
        client.post(
            f"/doctor/patients/{alex_ref}/notes",
            data={
                "note_text": "PRIVATE_CLINICAL_NOTE_ONLY_FOR_DOCTOR",
                "share_with_patient": "",
            },
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert (
        client.post(
            f"/doctor/patients/{alex_ref}/notes",
            data={
                "note_text": "SHARED_INSTRUCTION_HYDRATE_BEFORE_TASKS",
                "share_with_patient": "true",
            },
            follow_redirects=False,
        ).status_code
        == 303
    )
    doc_detail = client.get(f"/doctor/patients/{alex_ref}")
    assert "PRIVATE_CLINICAL_NOTE_ONLY_FOR_DOCTOR" in doc_detail.text
    assert "SHARED_INSTRUCTION_HYDRATE_BEFORE_TASKS" in doc_detail.text
    _logout(client)

    # Patient sees ONLY the shared instruction, never the private doctor note
    _login(client, "patient.alex", "patient1234")
    pat_page = client.get("/patient")
    assert "SHARED_INSTRUCTION_HYDRATE_BEFORE_TASKS" in pat_page.text
    assert "PRIVATE_CLINICAL_NOTE_ONLY_FOR_DOCTOR" not in pat_page.text
    _logout(client)

    # Caregiver starts with `view_progress` granted -> sees shared instruction (never private)
    _login(client, "caregiver.sam", "caregiver1234")
    cg_before = client.get("/caregiver")
    assert "SHARED_INSTRUCTION_HYDRATE_BEFORE_TASKS" in cg_before.text
    assert "PRIVATE_CLINICAL_NOTE_ONLY_FOR_DOCTOR" not in cg_before.text
    _logout(client)

    # Patient revokes `view_progress` -> Caregiver immediately loses access
    _login(client, "patient.alex", "patient1234")
    client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "view_progress",
            "enabled": "false",
        },
        follow_redirects=False,
    )
    _logout(client)

    _login(client, "caregiver.sam", "caregiver1234")
    cg_after = client.get("/caregiver")
    assert "SHARED_INSTRUCTION_HYDRATE_BEFORE_TASKS" not in cg_after.text
    assert "view_progress" in cg_after.text


def test_unassigned_doctor_cannot_add_clinical_note(monitoring_env) -> None:
    client, app = monitoring_env

    with app.state.db_manager.ClinicalSessionLocal() as db:
        other_doc = User(
            username="dr.stranger",
            display_name="Dr. Stranger",
            role=UserRole.DOCTOR,
            password_hash=hash_password("stranger1234"),
        )
        db.add(other_doc)
        db.commit()
        alex = db.scalar(select(PatientProfile).limit(1))
        assert alex is not None
        alex_ref = alex.patient_ref_id

    _login(client, "dr.stranger", "stranger1234")
    resp = client.post(
        f"/doctor/patients/{alex_ref}/notes",
        data={"note_text": "Unauthorized note", "share_with_patient": "true"},
        follow_redirects=False,
    )
    assert resp.status_code == 403
