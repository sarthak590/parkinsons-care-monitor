"""Deterministic Policy Decision Point (RBAC + Care-Team + Consent).

All authorization checks live here in pure Python (never delegated to an LLM).
Every Doctor, Patient, and Caregiver route calls these helpers before reading
or modifying any patient data.
"""

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from pcm_app.core.models import (
    CareTeamLink,
    ConsentGrant,
    ConsentScope,
    PatientProfile,
    User,
    UserRole,
)

# Human-friendly descriptions for consent scopes managed by patients
CONSENT_SCOPE_LABELS: dict[str, str] = {
    ConsentScope.VIEW_STAGE: "View recorded Parkinson's disease stage",
    ConsentScope.VIEW_PROGRESS: "View permitted longitudinal progress summaries",
    ConsentScope.ASSIST_ASSESSMENTS: "Assist with completing assigned assessments",
    ConsentScope.VIEW_MED_REMINDERS: "Receive medication reminders and adherence alerts",
    ConsentScope.MESSAGE_DOCTOR: "Send observations and receive doctor instructions",
}


def require_role(user: User | None, allowed_roles: set[UserRole]) -> User:
    """Ensure the request has an authenticated user with one of `allowed_roles`."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    if user.role not in {role.value for role in allowed_roles}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this portal.",
        )
    return user


def is_assigned_doctor(db: Session, doctor_user_id: str, patient_ref_id: str) -> bool:
    """Return True only if the doctor has an active CareTeamLink for this patient."""
    link_id = db.scalar(
        select(CareTeamLink.id).where(
            CareTeamLink.patient_ref_id == patient_ref_id,
            CareTeamLink.member_user_id == doctor_user_id,
            CareTeamLink.relationship_role == UserRole.DOCTOR,
            CareTeamLink.is_active.is_(True),
        )
    )
    return link_id is not None


def is_assigned_caregiver(db: Session, caregiver_user_id: str, patient_ref_id: str) -> bool:
    """Return True only if the caregiver has an active CareTeamLink for this patient."""
    link_id = db.scalar(
        select(CareTeamLink.id).where(
            CareTeamLink.patient_ref_id == patient_ref_id,
            CareTeamLink.member_user_id == caregiver_user_id,
            CareTeamLink.relationship_role == UserRole.CAREGIVER,
            CareTeamLink.is_active.is_(True),
        )
    )
    return link_id is not None


def is_patient_owner(db: Session, user_id: str, patient_ref_id: str) -> bool:
    """Return True only if `user_id` is the patient account owning `patient_ref_id`."""
    profile_ref = db.scalar(
        select(PatientProfile.patient_ref_id).where(
            PatientProfile.patient_ref_id == patient_ref_id,
            PatientProfile.user_id == user_id,
        )
    )
    return profile_ref is not None


def get_active_consents(db: Session, patient_ref_id: str, grantee_user_id: str) -> set[str]:
    """Return the set of currently active (unrevoked) consent scopes for a grantee."""
    scopes = db.scalars(
        select(ConsentGrant.scope).where(
            ConsentGrant.patient_ref_id == patient_ref_id,
            ConsentGrant.grantee_user_id == grantee_user_id,
            ConsentGrant.revoked_at.is_(None),
        )
    )
    return set(scopes)


def has_consent(db: Session, patient_ref_id: str, grantee_user_id: str, scope: str) -> bool:
    """Return True if the grantee is linked as caregiver AND has the active consent scope."""
    if not is_assigned_caregiver(db, grantee_user_id, patient_ref_id):
        return False
    return scope in get_active_consents(db, patient_ref_id, grantee_user_id)


def has_patient_self_consent(db: Session, patient_ref_id: str, scope: str) -> bool:
    """Return True if the patient has an active self-consent (e.g. `retain_raw_audio`)."""
    profile = db.get(PatientProfile, patient_ref_id)
    if profile is None or profile.user_id is None:
        return False
    return scope in get_active_consents(db, patient_ref_id, profile.user_id)


def require_doctor_for_patient(db: Session, user: User, patient_ref_id: str) -> None:
    """Verify user is a doctor actively assigned to `patient_ref_id`."""
    require_role(user, {UserRole.DOCTOR})
    if not is_assigned_doctor(db, user.id, patient_ref_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not assigned to this patient.",
        )


def require_consent_manager(db: Session, user: User, patient_ref_id: str) -> None:
    """Verify user is either the patient themselves or their assigned doctor."""
    if user.role == UserRole.PATIENT and is_patient_owner(db, user.id, patient_ref_id):
        return
    if user.role == UserRole.DOCTOR and is_assigned_doctor(db, user.id, patient_ref_id):
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You do not have permission to manage consents for this patient.",
    )


def list_doctor_patient_refs(db: Session, doctor_user_id: str) -> list[str]:
    """Return all patient_ref_ids assigned to this doctor."""
    return list(
        db.scalars(
            select(CareTeamLink.patient_ref_id).where(
                CareTeamLink.member_user_id == doctor_user_id,
                CareTeamLink.relationship_role == UserRole.DOCTOR,
                CareTeamLink.is_active.is_(True),
            )
        )
    )


def list_caregiver_patient_refs(db: Session, caregiver_user_id: str) -> list[str]:
    """Return all patient_ref_ids linked to this caregiver."""
    return list(
        db.scalars(
            select(CareTeamLink.patient_ref_id).where(
                CareTeamLink.member_user_id == caregiver_user_id,
                CareTeamLink.relationship_role == UserRole.CAREGIVER,
                CareTeamLink.is_active.is_(True),
            )
        )
    )
