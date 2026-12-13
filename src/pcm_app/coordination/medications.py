"""Medication reminder schedules and adherence logging (Human-Entered Only).

Clinical Safety Boundaries:
- Schedules here are REMINDERS ONLY (never electronic prescriptions or dosing orders).
- Only the assigned doctor or the patient themselves can create or deactivate schedules.
- Caregivers and AI agents can NEVER create, edit, or delete medication schedules.
- Caregivers can view reminders and help log adherence ONLY with active
  `view_med_reminders` consent from the patient.
"""

import re
from dataclasses import dataclass
from datetime import timedelta

from fastapi import HTTPException, status
from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from pcm_app.core.models import (
    ConsentScope,
    MedicationAdherenceStatus,
    MedicationLog,
    MedicationSchedule,
    User,
    UserRole,
    utc_now,
)
from pcm_app.core.permissions import (
    has_consent,
    is_patient_owner,
    require_consent_manager,
)
from pcm_app.core.security import _as_utc, write_audit_log

TIME_24H_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
VALID_ADHERENCE_STATUSES = {s.value for s in MedicationAdherenceStatus}


@dataclass
class ScheduleWithTodayStatus:
    schedule: MedicationSchedule
    today_log: MedicationLog | None


@dataclass
class AdherenceSummary:
    total_logs: int
    taken_count: int
    delayed_count: int
    skipped_count: int
    adherence_pct: float | None
    recent_logs: list[tuple[MedicationLog, str]]


def create_medication_schedule(
    clinical_db: Session,
    *,
    actor: User,
    patient_ref_id: str,
    medication_label: str,
    scheduled_time_local: str,
    dose_note: str = "",
) -> MedicationSchedule:
    """Create a medication reminder schedule (assigned doctor or patient owner ONLY)."""
    require_consent_manager(clinical_db, actor, patient_ref_id)

    label = medication_label.strip()
    if not label:
        raise ValueError("Medication reminder label is required.")

    time_str = scheduled_time_local.strip()
    if not TIME_24H_RE.fullmatch(time_str):
        raise ValueError("Scheduled time must be in 24-hour HH:MM format (e.g., 08:00 or 14:30).")

    schedule = MedicationSchedule(
        patient_ref_id=patient_ref_id,
        medication_label=label[:140],
        dose_note=dose_note.strip()[:240],
        scheduled_time_local=time_str,
        is_active=True,
        created_by_user_id=actor.id,
        created_by_role=actor.role,
    )
    clinical_db.add(schedule)
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=actor.id,
        actor_role=actor.role,
        action="medication_schedule_created",
        resource_type="medication_schedule",
        resource_id=patient_ref_id,
        detail=f"Added reminder '{label}' at {time_str}.",
    )
    return schedule


def deactivate_medication_schedule(
    clinical_db: Session,
    *,
    actor: User,
    patient_ref_id: str,
    schedule_id: str,
) -> MedicationSchedule:
    """Soft-disable an active reminder schedule while preserving historical adherence logs."""
    require_consent_manager(clinical_db, actor, patient_ref_id)

    schedule = clinical_db.get(MedicationSchedule, schedule_id)
    if schedule is None or schedule.patient_ref_id != patient_ref_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Medication reminder schedule not found.",
        )

    schedule.is_active = False
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=actor.id,
        actor_role=actor.role,
        action="medication_schedule_deactivated",
        resource_type="medication_schedule",
        resource_id=patient_ref_id,
        detail=(
            f"Deactivated reminder '{schedule.medication_label}' "
            f"({schedule.scheduled_time_local})."
        ),
    )
    return schedule


def log_medication_adherence(
    clinical_db: Session,
    *,
    actor: User,
    schedule_id: str,
    adherence_status: str,
    notes: str = "",
) -> MedicationLog:
    """Record taken/delayed/skipped for a reminder (patient or consented caregiver)."""
    schedule = clinical_db.get(MedicationSchedule, schedule_id)
    if schedule is None or not schedule.is_active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active medication reminder schedule not found.",
        )

    allowed = False
    if actor.role == UserRole.PATIENT and is_patient_owner(
        clinical_db, actor.id, schedule.patient_ref_id
    ):
        allowed = True
    elif actor.role == UserRole.CAREGIVER and has_consent(
        clinical_db,
        schedule.patient_ref_id,
        actor.id,
        ConsentScope.VIEW_MED_REMINDERS,
    ):
        allowed = True

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to log medication adherence for this patient.",
        )

    cleaned_status = adherence_status.strip().lower()
    if cleaned_status not in VALID_ADHERENCE_STATUSES:
        raise ValueError("Adherence status must be 'taken', 'delayed', or 'skipped'.")

    entry = MedicationLog(
        schedule_id=schedule.id,
        patient_ref_id=schedule.patient_ref_id,
        status=cleaned_status,
        logged_by_user_id=actor.id,
        logged_by_role=actor.role,
        notes=notes.strip(),
    )
    clinical_db.add(entry)
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=actor.id,
        actor_role=actor.role,
        action="medication_adherence_logged",
        resource_type="medication_log",
        resource_id=schedule.patient_ref_id,
        detail=(
            f"Logged '{cleaned_status}' for reminder '{schedule.medication_label}' "
            f"({schedule.scheduled_time_local})."
        ),
    )
    return entry


def get_due_reminders_for_patient(
    clinical_db: Session,
    patient_ref_id: str,
) -> list[ScheduleWithTodayStatus]:
    """Return active reminder schedules ordered by time, plus today's latest log if any."""
    schedules = list(
        clinical_db.scalars(
            select(MedicationSchedule)
            .where(
                MedicationSchedule.patient_ref_id == patient_ref_id,
                MedicationSchedule.is_active.is_(True),
            )
            .order_by(asc(MedicationSchedule.scheduled_time_local))
        )
    )
    today_utc = utc_now().date()

    items: list[ScheduleWithTodayStatus] = []
    for sched in schedules:
        latest_log = clinical_db.scalar(
            select(MedicationLog)
            .where(MedicationLog.schedule_id == sched.id)
            .order_by(desc(MedicationLog.logged_at))
            .limit(1)
        )
        if latest_log is not None and _as_utc(latest_log.logged_at).date() != today_utc:
            latest_log = None
        items.append(ScheduleWithTodayStatus(schedule=sched, today_log=latest_log))
    return items


def compute_adherence_summary(
    clinical_db: Session,
    patient_ref_id: str,
    *,
    days: int = 14,
    recent_limit: int = 10,
) -> AdherenceSummary:
    """Summarize recent medication adherence logs (descriptive counts only)."""
    cutoff = utc_now() - timedelta(days=days)
    all_logs = list(
        clinical_db.scalars(
            select(MedicationLog)
            .where(MedicationLog.patient_ref_id == patient_ref_id)
            .order_by(desc(MedicationLog.logged_at))
        )
    )
    window_logs = [log for log in all_logs if _as_utc(log.logged_at) >= cutoff]

    taken = sum(1 for log in window_logs if log.status == MedicationAdherenceStatus.TAKEN)
    delayed = sum(1 for log in window_logs if log.status == MedicationAdherenceStatus.DELAYED)
    skipped = sum(1 for log in window_logs if log.status == MedicationAdherenceStatus.SKIPPED)
    total = len(window_logs)
    adherence_pct = round(((taken + delayed) / total) * 100.0, 1) if total > 0 else None

    schedule_labels = {
        s.id: f"{s.medication_label} ({s.scheduled_time_local})"
        for s in clinical_db.scalars(
            select(MedicationSchedule).where(
                MedicationSchedule.patient_ref_id == patient_ref_id
            )
        )
    }
    recent_pairs = [
        (log, schedule_labels.get(log.schedule_id, "Medication Reminder"))
        for log in all_logs[:recent_limit]
    ]

    return AdherenceSummary(
        total_logs=total,
        taken_count=taken,
        delayed_count=delayed,
        skipped_count=skipped,
        adherence_pct=adherence_pct,
        recent_logs=recent_pairs,
    )
