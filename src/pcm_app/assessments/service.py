"""Consent-checked assessment submission and longitudinal measurement storage."""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.assessments.tapping import TapEvent, extract_tapping_features
from pcm_app.assessments.voice import extract_voice_features
from pcm_app.core.models import (
    AssessmentAssignment,
    AssessmentSession,
    ConsentScope,
    DerivedMeasurement,
    RawMediaRecord,
    User,
    UserRole,
    utc_now,
)
from pcm_app.core.permissions import has_consent, has_patient_self_consent, is_patient_owner
from pcm_app.core.security import _as_utc, write_audit_log
from pcm_app.monitoring.service import recompute_patient_baselines

CHECKIN_PIPELINE_VERSION = "checkin_v1.0"

MEDICATION_STATES: list[tuple[str, str]] = [
    ("on", "ON — Medication feels active / working well"),
    ("off", "OFF — Medication feels worn off or before next dose"),
    ("transitioning", "Transitioning (wearing on or off)"),
    ("not_taking", "Not currently taking dopaminergic medication"),
    ("unsure", "Unsure / Prefer not to say"),
]
VALID_MEDICATION_STATE_KEYS = {key for key, _ in MEDICATION_STATES}


@dataclass
class SessionWithMetrics:
    session: AssessmentSession
    measurements: list[DerivedMeasurement]
    assisted_by_name: str | None


def require_assessment_performer(
    clinical_db: Session,
    actor: User,
    assignment: AssessmentAssignment,
) -> str | None:
    """Verify `actor` is allowed to complete `assignment`.

    Returns `assisted_by_caregiver_id` (None if patient self-completed, or caregiver.id
    if a consented caregiver assisted). Raises 403 otherwise.
    """
    if actor.role == UserRole.PATIENT and is_patient_owner(
        clinical_db, actor.id, assignment.patient_ref_id
    ):
        return None

    if actor.role == UserRole.CAREGIVER and has_consent(
        clinical_db,
        assignment.patient_ref_id,
        actor.id,
        ConsentScope.ASSIST_ASSESSMENTS,
    ):
        return actor.id

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You do not have permission to complete or assist with this assessment.",
    )


def get_authorized_assignment(
    clinical_db: Session,
    actor: User,
    assignment_id: str,
) -> tuple[AssessmentAssignment, str | None]:
    assignment = clinical_db.get(AssessmentAssignment, assignment_id)
    if assignment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment assignment not found.",
        )
    assisted_by_id = require_assessment_performer(clinical_db, actor, assignment)
    return assignment, assisted_by_id


def _normalize_med_state(medication_state: str) -> str:
    cleaned = medication_state.strip().lower()
    return cleaned if cleaned in VALID_MEDICATION_STATE_KEYS else "unsure"


def submit_daily_checkin(
    clinical_db: Session,
    *,
    actor: User,
    assignment_id: str,
    medication_state: str,
    fatigue_score: int,
    sleep_quality_score: int,
    mobility_comfort_score: int,
    notes: str = "",
    device_metadata: str = "",
) -> AssessmentSession:
    """Save a structured Daily Medication & Symptom Check-In session + derived metrics."""
    assignment, assisted_by_id = get_authorized_assignment(clinical_db, actor, assignment_id)
    if assignment.module_id != "daily_checkin":
        raise ValueError("Assignment module mismatch: expected daily_checkin.")

    for label, score in [
        ("Fatigue", fatigue_score),
        ("Sleep quality", sleep_quality_score),
        ("Mobility comfort", mobility_comfort_score),
    ]:
        if not (1 <= score <= 5):
            raise ValueError(f"{label} rating must be between 1 and 5.")

    session = AssessmentSession(
        assignment_id=assignment.id,
        patient_ref_id=assignment.patient_ref_id,
        module_id="daily_checkin",
        completed_by_user_id=actor.id,
        assisted_by_caregiver_id=assisted_by_id,
        medication_state=_normalize_med_state(medication_state),
        device_metadata=device_metadata[:200],
        quality_flag="valid",
        notes=notes.strip(),
    )
    clinical_db.add(session)
    clinical_db.flush()

    metrics = [
        ("fatigue_score", float(fatigue_score), "scale_1_5"),
        ("sleep_quality_score", float(sleep_quality_score), "scale_1_5"),
        ("mobility_comfort_score", float(mobility_comfort_score), "scale_1_5"),
    ]
    for name, value, unit in metrics:
        clinical_db.add(
            DerivedMeasurement(
                session_id=session.id,
                patient_ref_id=assignment.patient_ref_id,
                module_id="daily_checkin",
                metric_name=name,
                metric_value=value,
                unit=unit,
                quality_flag="valid",
                pipeline_version=CHECKIN_PIPELINE_VERSION,
                recorded_at=session.completed_at,
            )
        )

    clinical_db.commit()
    recompute_patient_baselines(clinical_db, assignment.patient_ref_id)

    write_audit_log(
        clinical_db,
        actor_user_id=actor.id,
        actor_role=actor.role,
        action="assessment_completed",
        resource_type="assessment_session",
        resource_id=assignment.patient_ref_id,
        detail=(
            f"Completed daily_checkin (session={session.id[:8]}, "
            f"med_state={session.medication_state}, assisted={assisted_by_id is not None})."
        ),
    )
    return session


def submit_finger_tapping(
    clinical_db: Session,
    *,
    actor: User,
    assignment_id: str,
    medication_state: str,
    tap_events_json: str,
    duration_ms: float = 20000.0,
    notes: str = "",
    device_metadata: str = "",
) -> AssessmentSession:
    """Extract tapping metrics in pure Python and save timestamped derived measurements."""
    assignment, assisted_by_id = get_authorized_assignment(clinical_db, actor, assignment_id)
    if assignment.module_id != "finger_tapping":
        raise ValueError("Assignment module mismatch: expected finger_tapping.")

    try:
        raw_events = json.loads(tap_events_json)
        if not isinstance(raw_events, list):
            raise ValueError("Tap events must be a JSON list.")
        parsed_events = [
            TapEvent(timestamp_ms=float(item["t"]), target=str(item["target"]).lower())  # type: ignore[arg-type]
            for item in raw_events
            if isinstance(item, dict) and "t" in item and "target" in item
        ]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid tap recording payload: {exc}") from exc

    extracted = extract_tapping_features(parsed_events, duration_ms=duration_ms)

    session = AssessmentSession(
        assignment_id=assignment.id,
        patient_ref_id=assignment.patient_ref_id,
        module_id="finger_tapping",
        completed_by_user_id=actor.id,
        assisted_by_caregiver_id=assisted_by_id,
        medication_state=_normalize_med_state(medication_state),
        device_metadata=device_metadata[:200],
        quality_flag=extracted.quality_flag,
        notes=notes.strip(),
    )
    clinical_db.add(session)
    clinical_db.flush()

    for name, value, unit in extracted.as_measurement_rows():
        clinical_db.add(
            DerivedMeasurement(
                session_id=session.id,
                patient_ref_id=assignment.patient_ref_id,
                module_id="finger_tapping",
                metric_name=name,
                metric_value=value,
                unit=unit,
                quality_flag=extracted.quality_flag,
                pipeline_version=extracted.pipeline_version,
                recorded_at=session.completed_at,
            )
        )

    clinical_db.commit()
    recompute_patient_baselines(clinical_db, assignment.patient_ref_id)

    write_audit_log(
        clinical_db,
        actor_user_id=actor.id,
        actor_role=actor.role,
        action="assessment_completed",
        resource_type="assessment_session",
        resource_id=assignment.patient_ref_id,
        detail=(
            f"Completed finger_tapping (session={session.id[:8]}, "
            f"taps={extracted.tap_count}, quality={extracted.quality_flag}, "
            f"med_state={session.medication_state}, assisted={assisted_by_id is not None})."
        ),
    )
    return session


def submit_voice_phonation(
    clinical_db: Session,
    *,
    actor: User,
    assignment_id: str,
    medication_state: str,
    wav_bytes: bytes,
    ephemeral_media_dir: Path,
    ttl_hours: int = 24,
    notes: str = "",
    device_metadata: str = "",
) -> tuple[AssessmentSession, bool]:
    """Extract voice metrics in memory and purge raw audio by default (biometric privacy).

    Returns (session, raw_audio_retained). Raw audio is persisted to `ephemeral_media_dir`
    with a strict TTL ONLY if the patient explicitly granted `retain_raw_audio` consent.
    """
    assignment, assisted_by_id = get_authorized_assignment(clinical_db, actor, assignment_id)
    if assignment.module_id != "voice_phonation":
        raise ValueError("Assignment module mismatch: expected voice_phonation.")
    if not wav_bytes:
        raise ValueError("No audio recording was received.")
    if len(wav_bytes) > 10 * 1024 * 1024:
        raise ValueError("Audio file exceeds the 10 MB safety limit.")

    extracted = extract_voice_features(wav_bytes)

    session = AssessmentSession(
        assignment_id=assignment.id,
        patient_ref_id=assignment.patient_ref_id,
        module_id="voice_phonation",
        completed_by_user_id=actor.id,
        assisted_by_caregiver_id=assisted_by_id,
        medication_state=_normalize_med_state(medication_state),
        device_metadata=device_metadata[:200],
        quality_flag=extracted.quality_flag,
        notes=notes.strip(),
    )
    clinical_db.add(session)
    clinical_db.flush()

    for name, value, unit in extracted.as_measurement_rows():
        clinical_db.add(
            DerivedMeasurement(
                session_id=session.id,
                patient_ref_id=assignment.patient_ref_id,
                module_id="voice_phonation",
                metric_name=name,
                metric_value=value,
                unit=unit,
                quality_flag=extracted.quality_flag,
                pipeline_version=extracted.pipeline_version,
                recorded_at=session.completed_at,
            )
        )

    retain_allowed = has_patient_self_consent(
        clinical_db, assignment.patient_ref_id, ConsentScope.RETAIN_RAW_AUDIO
    )
    if retain_allowed:
        ephemeral_media_dir.mkdir(parents=True, exist_ok=True)
        out_path = (ephemeral_media_dir / f"{session.id}.wav").resolve()
        out_path.write_bytes(wav_bytes)
        clinical_db.add(
            RawMediaRecord(
                session_id=session.id,
                patient_ref_id=assignment.patient_ref_id,
                file_path=str(out_path),
                mime_type="audio/wav",
                expires_at=utc_now() + timedelta(hours=ttl_hours),
            )
        )

    clinical_db.commit()
    recompute_patient_baselines(clinical_db, assignment.patient_ref_id)

    write_audit_log(
        clinical_db,
        actor_user_id=actor.id,
        actor_role=actor.role,
        action="assessment_completed",
        resource_type="assessment_session",
        resource_id=assignment.patient_ref_id,
        detail=(
            f"Completed voice_phonation (session={session.id[:8]}, "
            f"quality={extracted.quality_flag}, raw_audio_retained={retain_allowed}, "
            f"med_state={session.medication_state}, assisted={assisted_by_id is not None})."
        ),
    )
    return session, retain_allowed


def purge_expired_raw_media(
    clinical_db: Session,
    *,
    now: datetime | None = None,
) -> int:
    """Delete expired raw audio blobs from disk and stamp `purged_at` in clinical.db."""
    cutoff = now or utc_now()
    records = list(
        clinical_db.scalars(
            select(RawMediaRecord).where(RawMediaRecord.purged_at.is_(None))
        )
    )
    purged_count = 0
    for rec in records:
        if _as_utc(rec.expires_at) <= _as_utc(cutoff):
            path = Path(rec.file_path)
            if path.exists():
                path.unlink()
            rec.purged_at = cutoff
            purged_count += 1

    if purged_count > 0:
        clinical_db.commit()
        write_audit_log(
            clinical_db,
            actor_user_id=None,
            actor_role="system_ttl_cleaner",
            action="raw_media_purged",
            resource_type="raw_media_record",
            resource_id="batch",
            detail=f"Purged {purged_count} expired raw media file(s).",
        )
    return purged_count


def purge_patient_raw_media(
    clinical_db: Session,
    *,
    patient_ref_id: str,
    actor: User,
) -> int:
    """Immediately delete all retained raw audio for a patient (e.g. on consent revoke)."""
    records = list(
        clinical_db.scalars(
            select(RawMediaRecord).where(
                RawMediaRecord.patient_ref_id == patient_ref_id,
                RawMediaRecord.purged_at.is_(None),
            )
        )
    )
    now = utc_now()
    count = 0
    for rec in records:
        path = Path(rec.file_path)
        if path.exists():
            path.unlink()
        rec.purged_at = now
        count += 1

    if count > 0:
        clinical_db.commit()
        write_audit_log(
            clinical_db,
            actor_user_id=actor.id,
            actor_role=actor.role,
            action="raw_media_purged",
            resource_type="raw_media_record",
            resource_id=patient_ref_id,
            detail=f"Immediately purged {count} retained raw audio file(s) after consent change.",
        )
    return count


def list_patient_sessions_with_metrics(
    clinical_db: Session,
    patient_ref_id: str,
    limit: int = 12,
) -> list[SessionWithMetrics]:
    """Return recent completed sessions along with their extracted derived measurements."""
    sessions = list(
        clinical_db.scalars(
            select(AssessmentSession)
            .where(AssessmentSession.patient_ref_id == patient_ref_id)
            .order_by(desc(AssessmentSession.completed_at))
            .limit(limit)
        )
    )
    results: list[SessionWithMetrics] = []
    for sess in sessions:
        measurements = list(
            clinical_db.scalars(
                select(DerivedMeasurement)
                .where(DerivedMeasurement.session_id == sess.id)
                .order_by(DerivedMeasurement.metric_name)
            )
        )
        assisted_name: str | None = None
        if sess.assisted_by_caregiver_id:
            cg = clinical_db.get(User, sess.assisted_by_caregiver_id)
            assisted_name = cg.display_name if cg else "Caregiver"
        results.append(
            SessionWithMetrics(
                session=sess,
                measurements=measurements,
                assisted_by_name=assisted_name,
            )
        )
    return results
