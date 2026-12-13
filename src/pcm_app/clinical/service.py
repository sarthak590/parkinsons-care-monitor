"""Clinical workflows for patient onboarding, disease staging, and caregiver consents.

Every state-changing operation enforces the central Policy Guard and appends
an entry to the immutable `audit_logs` table.
"""

from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.core.models import (
    CareTeamLink,
    ConsentGrant,
    DiseaseStageRecord,
    PatientPII,
    PatientProfile,
    User,
    UserRole,
    utc_now,
)
from pcm_app.core.permissions import (
    CONSENT_SCOPE_LABELS,
    is_assigned_caregiver,
    require_consent_manager,
    require_doctor_for_patient,
    require_role,
)
from pcm_app.core.security import hash_password, write_audit_log

HOEHN_AND_YAHR_STAGES = [
    "Stage 1",
    "Stage 1.5",
    "Stage 2",
    "Stage 2.5",
    "Stage 3",
    "Stage 4",
    "Stage 5",
]


def get_latest_stage(db: Session, patient_ref_id: str) -> DiseaseStageRecord | None:
    """Return the most recent doctor-recorded stage for a patient."""
    return db.scalar(
        select(DiseaseStageRecord)
        .where(DiseaseStageRecord.patient_ref_id == patient_ref_id)
        .order_by(desc(DiseaseStageRecord.recorded_at), desc(DiseaseStageRecord.id))
        .limit(1)
    )


def get_stage_history(db: Session, patient_ref_id: str) -> list[DiseaseStageRecord]:
    """Return the full append-only stage history (newest first)."""
    return list(
        db.scalars(
            select(DiseaseStageRecord)
            .where(DiseaseStageRecord.patient_ref_id == patient_ref_id)
            .order_by(desc(DiseaseStageRecord.recorded_at), desc(DiseaseStageRecord.id))
        )
    )


def create_patient_account(
    clinical_db: Session,
    pii_db: Session,
    *,
    doctor: User,
    username: str,
    password: str,
    full_name: str,
    date_of_birth: str = "",
    email: str = "",
    phone: str = "",
    emergency_contact: str = "",
    medical_history_summary: str = "",
    initial_stage: str = "",
    stage_notes: str = "",
) -> PatientProfile:
    """Doctor creates a patient account, splitting PII and clinical data cleanly."""
    require_role(doctor, {UserRole.DOCTOR})

    normalized_username = username.strip().lower()
    if not normalized_username:
        raise ValueError("Username is required.")
    if not full_name.strip():
        raise ValueError("Patient full name is required.")

    existing = clinical_db.scalar(select(User.id).where(User.username == normalized_username))
    if existing is not None:
        raise ValueError(f"Username '{normalized_username}' is already taken.")

    # Store non-identifying short label on User; full PII goes ONLY in `patient_pii.db`.
    patient_user = User(
        username=normalized_username,
        display_name=f"Patient ({normalized_username})",
        role=UserRole.PATIENT,
        password_hash=hash_password(password),
    )
    clinical_db.add(patient_user)
    clinical_db.flush()

    profile = PatientProfile(
        user_id=patient_user.id,
        medical_history_summary=medical_history_summary.strip(),
        created_by_doctor_id=doctor.id,
    )
    clinical_db.add(profile)
    clinical_db.flush()

    clinical_db.add(
        CareTeamLink(
            patient_ref_id=profile.patient_ref_id,
            member_user_id=doctor.id,
            relationship_role=UserRole.DOCTOR,
        )
    )

    if initial_stage.strip():
        clinical_db.add(
            DiseaseStageRecord(
                patient_ref_id=profile.patient_ref_id,
                staging_system="hoehn_and_yahr",
                stage_value=initial_stage.strip(),
                clinical_notes=stage_notes.strip(),
                recorded_by_doctor_id=doctor.id,
            )
        )

    pii_row = PatientPII(
        patient_ref_id=profile.patient_ref_id,
        full_name=full_name.strip(),
        date_of_birth=date_of_birth.strip() or None,
        email=email.strip() or None,
        phone=phone.strip() or None,
        emergency_contact=emergency_contact.strip() or None,
    )
    pii_db.add(pii_row)

    clinical_db.commit()
    pii_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="create_patient_account",
        resource_type="patient_profile",
        resource_id=profile.patient_ref_id,
        detail=f"Created patient account '{normalized_username}' with isolated PII.",
    )
    return profile


def record_disease_stage(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
    stage_value: str,
    clinical_notes: str = "",
    staging_system: str = "hoehn_and_yahr",
) -> DiseaseStageRecord:
    """Append a new doctor-recorded Parkinson's stage (never overwrites history)."""
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    cleaned_stage = stage_value.strip()
    if not cleaned_stage:
        raise ValueError("Disease stage value is required.")

    record = DiseaseStageRecord(
        patient_ref_id=patient_ref_id,
        staging_system=staging_system,
        stage_value=cleaned_stage,
        clinical_notes=clinical_notes.strip(),
        recorded_by_doctor_id=doctor.id,
    )
    clinical_db.add(record)
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="record_disease_stage",
        resource_type="disease_stage_record",
        resource_id=patient_ref_id,
        detail=f"Recorded {staging_system}: {cleaned_stage}",
    )
    return record


def link_or_create_caregiver(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
    caregiver_username: str,
    display_name: str = "",
    password: str = "",
) -> User:
    """Link an existing caregiver or create a new caregiver account (0 consents by default)."""
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    normalized = caregiver_username.strip().lower()
    if not normalized:
        raise ValueError("Caregiver username is required.")

    caregiver = clinical_db.scalar(select(User).where(User.username == normalized))
    if caregiver is None:
        if not display_name.strip() or not password:
            raise ValueError(
                "New caregiver accounts require a display name and password (8+ chars)."
            )
        caregiver = User(
            username=normalized,
            display_name=display_name.strip(),
            role=UserRole.CAREGIVER,
            password_hash=hash_password(password),
        )
        clinical_db.add(caregiver)
        clinical_db.flush()
    elif caregiver.role != UserRole.CAREGIVER:
        raise ValueError(f"User '{normalized}' exists but is not a caregiver account.")

    if not is_assigned_caregiver(clinical_db, caregiver.id, patient_ref_id):
        clinical_db.add(
            CareTeamLink(
                patient_ref_id=patient_ref_id,
                member_user_id=caregiver.id,
                relationship_role=UserRole.CAREGIVER,
            )
        )
        clinical_db.commit()

        write_audit_log(
            clinical_db,
            actor_user_id=doctor.id,
            actor_role=doctor.role,
            action="link_caregiver",
            resource_type="care_team_link",
            resource_id=patient_ref_id,
            detail=f"Linked caregiver '{normalized}' (no consents granted yet).",
        )

    return caregiver


def set_caregiver_consent(
    clinical_db: Session,
    *,
    actor: User,
    patient_ref_id: str,
    caregiver_user_id: str,
    scope: str,
    enabled: bool,
) -> None:
    """Grant or revoke a specific consent scope for a linked caregiver."""
    require_consent_manager(clinical_db, actor, patient_ref_id)

    if scope not in CONSENT_SCOPE_LABELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown consent scope: {scope}",
        )
    if not is_assigned_caregiver(clinical_db, caregiver_user_id, patient_ref_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Selected user is not an assigned caregiver for this patient.",
        )

    active_grants = list(
        clinical_db.scalars(
            select(ConsentGrant).where(
                ConsentGrant.patient_ref_id == patient_ref_id,
                ConsentGrant.grantee_user_id == caregiver_user_id,
                ConsentGrant.scope == scope,
                ConsentGrant.revoked_at.is_(None),
            )
        )
    )

    if enabled:
        if active_grants:
            return
        clinical_db.add(
            ConsentGrant(
                patient_ref_id=patient_ref_id,
                grantee_user_id=caregiver_user_id,
                scope=scope,
                granted_by_user_id=actor.id,
            )
        )
        clinical_db.commit()
        write_audit_log(
            clinical_db,
            actor_user_id=actor.id,
            actor_role=actor.role,
            action="consent_granted",
            resource_type="consent_grant",
            resource_id=patient_ref_id,
            detail=f"Granted '{scope}' to caregiver user_id={caregiver_user_id}.",
        )
    else:
        if not active_grants:
            return
        now = utc_now()
        for grant in active_grants:
            grant.revoked_at = now
        clinical_db.commit()
        write_audit_log(
            clinical_db,
            actor_user_id=actor.id,
            actor_role=actor.role,
            action="consent_revoked",
            resource_type="consent_grant",
            resource_id=patient_ref_id,
            detail=f"Revoked '{scope}' from caregiver user_id={caregiver_user_id}.",
        )


def set_patient_raw_audio_consent(
    clinical_db: Session,
    *,
    patient_user: User,
    patient_ref_id: str,
    enabled: bool,
) -> int:
    """Allow a patient to opt in/out of ephemeral raw audio retention (OFF by default).

    When turned OFF, any previously retained raw audio files are immediately purged.
    Returns the number of raw audio files purged.
    """
    from pcm_app.assessments.service import purge_patient_raw_media
    from pcm_app.core.models import ConsentScope
    from pcm_app.core.permissions import is_patient_owner

    require_role(patient_user, {UserRole.PATIENT})
    if not is_patient_owner(clinical_db, patient_user.id, patient_ref_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only manage your own biometric audio preferences.",
        )

    active_grants = list(
        clinical_db.scalars(
            select(ConsentGrant).where(
                ConsentGrant.patient_ref_id == patient_ref_id,
                ConsentGrant.grantee_user_id == patient_user.id,
                ConsentGrant.scope == ConsentScope.RETAIN_RAW_AUDIO,
                ConsentGrant.revoked_at.is_(None),
            )
        )
    )

    if enabled:
        if not active_grants:
            clinical_db.add(
                ConsentGrant(
                    patient_ref_id=patient_ref_id,
                    grantee_user_id=patient_user.id,
                    scope=ConsentScope.RETAIN_RAW_AUDIO,
                    granted_by_user_id=patient_user.id,
                )
            )
            clinical_db.commit()
            write_audit_log(
                clinical_db,
                actor_user_id=patient_user.id,
                actor_role=patient_user.role,
                action="consent_granted",
                resource_type="consent_grant",
                resource_id=patient_ref_id,
                detail="Patient opted into ephemeral raw audio retention (TTL-limited).",
            )
        return 0

    now = utc_now()
    for grant in active_grants:
        grant.revoked_at = now
    if active_grants:
        clinical_db.commit()
        write_audit_log(
            clinical_db,
            actor_user_id=patient_user.id,
            actor_role=patient_user.role,
            action="consent_revoked",
            resource_type="consent_grant",
            resource_id=patient_ref_id,
            detail="Patient opted out of raw audio retention; purging any stored audio.",
        )
    return purge_patient_raw_media(
        clinical_db, patient_ref_id=patient_ref_id, actor=patient_user
    )
