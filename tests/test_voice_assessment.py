"""Tests for Milestone 3 (Part 3B): voice phonation extraction & biometric privacy TTL purge."""

from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.assessments.service import purge_expired_raw_media
from pcm_app.assessments.voice import extract_voice_features, generate_synthetic_voice_wav
from pcm_app.config import Settings
from pcm_app.core.models import (
    AssessmentAssignment,
    AssessmentProtocol,
    PatientBaseline,
    PatientProfile,
    RawMediaRecord,
    utc_now,
)
from pcm_app.main import create_app


@pytest.fixture()
def voice_env(tmp_path: Path):
    media_dir = tmp_path / "ephemeral_media"
    settings = Settings(
        pii_database_url=f"sqlite:///{tmp_path / 'patient_pii.db'}",
        clinical_database_url=f"sqlite:///{tmp_path / 'clinical.db'}",
        ephemeral_media_dir=media_dir,
        raw_media_default_ttl_hours=24,
        seed_demo_data=True,
        llm_provider="mock",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, app, media_dir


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


def _setup_alex_voice_assignment(client: TestClient, app) -> tuple[str, str]:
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
                AssessmentAssignment.module_id == "voice_phonation",
            )
        )
        assert asg is not None
        return alex_ref, asg.id


def test_synthetic_steady_perturbed_and_noisy_voice_extraction() -> None:
    # 1. Steady 150 Hz synthetic vowel
    steady_wav = generate_synthetic_voice_wav(duration_sec=2.5, f0_hz=150.0, amplitude=0.45)
    steady = extract_voice_features(steady_wav)
    assert steady.quality_flag == "valid"
    assert steady.f0_mean_hz == pytest.approx(150.0, abs=4.0)
    assert steady.jitter_local_pct < 1.5
    assert steady.shimmer_local_pct < 1.5

    # 2. Perturbed pitch & amplitude synthetic vowel
    perturbed_wav = generate_synthetic_voice_wav(
        duration_sec=2.5,
        f0_hz=150.0,
        amplitude=0.45,
        pitch_wobble_pct=8.0,
        amp_wobble_pct=25.0,
    )
    perturbed = extract_voice_features(perturbed_wav)
    assert perturbed.quality_flag == "valid"
    assert perturbed.jitter_local_pct > steady.jitter_local_pct
    assert perturbed.shimmer_local_pct > steady.shimmer_local_pct

    # 3. Too-short clip is flagged
    short_wav = generate_synthetic_voice_wav(duration_sec=0.6, f0_hz=150.0)
    assert extract_voice_features(short_wav).quality_flag == "too_short"

    # 4. Near-silent clip is flagged as low_signal_or_noisy
    silent_wav = generate_synthetic_voice_wav(duration_sec=2.0, amplitude=0.0005)
    assert extract_voice_features(silent_wav).quality_flag == "low_signal_or_noisy"


def test_voice_submission_deletes_raw_audio_by_default_and_builds_baseline(voice_env) -> None:
    client, app, media_dir = voice_env
    alex_ref, voice_asg_id = _setup_alex_voice_assignment(client, app)

    _login(client, "patient.alex", "patient1234")
    assert client.get(f"/assessments/{voice_asg_id}").status_code == 200

    for f0 in (148.0, 152.0):
        wav_bytes = generate_synthetic_voice_wav(duration_sec=2.0, f0_hz=f0, amplitude=0.4)
        resp = client.post(
            f"/assessments/{voice_asg_id}/voice",
            data={"medication_state": "on", "notes": "Quiet room"},
            files={"audio_file": ("phonation.wav", wav_bytes, "audio/wav")},
        )
        assert resp.status_code == 200
        assert "deleted immediately in memory" in resp.text
        assert "f0_mean_hz" in resp.text
    _logout(client)

    # Confirm ZERO raw audio files were written to disk
    assert not media_dir.exists() or list(media_dir.glob("*.wav")) == []

    with app.state.db_manager.ClinicalSessionLocal() as db:
        raw_rows = list(db.scalars(select(RawMediaRecord)))
        f0_baseline = db.scalar(
            select(PatientBaseline).where(
                PatientBaseline.patient_ref_id == alex_ref,
                PatientBaseline.metric_name == "f0_mean_hz",
            )
        )
    assert raw_rows == []
    assert f0_baseline is not None
    assert f0_baseline.sample_count == 2
    assert f0_baseline.baseline_median == pytest.approx(150.0, abs=4.0)

    # Doctor sees Voice F0 chart on patient record
    _login(client, "dr.sharma", "doctor1234")
    doc_page = client.get(f"/doctor/patients/{alex_ref}")
    assert "Voice Fundamental Frequency" in doc_page.text


def test_voice_opt_in_retention_ttl_purge_and_instant_revoke_purge(voice_env) -> None:
    client, app, media_dir = voice_env
    alex_ref, voice_asg_id = _setup_alex_voice_assignment(client, app)

    # 1. Patient explicitly opts into temporary raw audio retention
    _login(client, "patient.alex", "patient1234")
    opt_in = client.post(
        "/patient/audio-privacy",
        data={"patient_ref_id": alex_ref, "enabled": "true"},
        follow_redirects=False,
    )
    assert opt_in.status_code == 303

    wav_bytes = generate_synthetic_voice_wav(duration_sec=2.0, f0_hz=155.0)
    resp1 = client.post(
        f"/assessments/{voice_asg_id}/voice",
        data={"medication_state": "on"},
        files={"audio_file": ("clip1.wav", wav_bytes, "audio/wav")},
    )
    assert resp1.status_code == 200
    assert "Raw audio retained temporarily" in resp1.text
    assert len(list(media_dir.glob("*.wav"))) == 1

    # 2. Simulate TTL expiration -> purge_expired_raw_media deletes the file
    with app.state.db_manager.ClinicalSessionLocal() as db:
        purged = purge_expired_raw_media(db, now=utc_now() + timedelta(hours=25))
    assert purged == 1
    assert list(media_dir.glob("*.wav")) == []

    # 3. Record a second clip, then opt out -> file is purged IMMEDIATELY
    resp2 = client.post(
        f"/assessments/{voice_asg_id}/voice",
        data={"medication_state": "off"},
        files={"audio_file": ("clip2.wav", wav_bytes, "audio/wav")},
    )
    assert resp2.status_code == 200
    assert len(list(media_dir.glob("*.wav"))) == 1

    opt_out = client.post(
        "/patient/audio-privacy",
        data={"patient_ref_id": alex_ref, "enabled": "false"},
        follow_redirects=False,
    )
    assert opt_out.status_code == 303
    assert list(media_dir.glob("*.wav")) == []
