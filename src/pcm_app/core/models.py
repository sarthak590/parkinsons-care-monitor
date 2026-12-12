"""SQLAlchemy ORM models split across the PII DB and the Clinical DB."""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from pcm_app.core.database import ClinicalBase, PiiBase


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_uuid() -> str:
    return str(uuid4())


class UserRole(StrEnum):
    DOCTOR = "doctor"
    PATIENT = "patient"
    CAREGIVER = "caregiver"


class ConsentScope(StrEnum):
    VIEW_STAGE = "view_stage"
    VIEW_PROGRESS = "view_progress"
    ASSIST_ASSESSMENTS = "assist_assessments"
    VIEW_MED_REMINDERS = "view_med_reminders"
    MESSAGE_DOCTOR = "message_doctor"
    RETAIN_RAW_AUDIO = "retain_raw_audio"


# ---------------------------------------------------------------------------
# 1. ISOLATED PII DATABASE (`patient_pii.db`)
# ---------------------------------------------------------------------------


class PatientPII(PiiBase):
    """Direct personal identifiers — stored ONLY in `patient_pii.db`."""

    __tablename__ = "patient_pii"

    patient_ref_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    date_of_birth: Mapped[str | None] = mapped_column(String(20), nullable=True)
    email: Mapped[str | None] = mapped_column(String(200), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(50), nullable=True)
    emergency_contact: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


# ---------------------------------------------------------------------------
# 2. PSEUDONYMIZED CLINICAL & OPERATIONS DATABASE (`clinical.db`)
# ---------------------------------------------------------------------------


class User(ClinicalBase):
    """Application login account for a Doctor, Patient, or Caregiver."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class UserSession(ClinicalBase):
    """Server-side login session storing only a SHA-256 hash of the cookie token."""

    __tablename__ = "user_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), index=True, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class PatientProfile(ClinicalBase):
    """Pseudonymized patient clinical profile (no real name, email, or phone here)."""

    __tablename__ = "patient_profiles"

    patient_ref_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), unique=True, nullable=True
    )
    medical_history_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_by_doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class CareTeamLink(ClinicalBase):
    """Links an assigned doctor or caregiver to a specific pseudonymized patient."""

    __tablename__ = "care_team_links"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    member_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), index=True, nullable=False
    )
    relationship_role: Mapped[str] = mapped_column(String(20), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ConsentGrant(ClinicalBase):
    """Granular, revocable permission granted for a caregiver or data feature."""

    __tablename__ = "consent_grants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    grantee_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), index=True, nullable=False
    )
    scope: Mapped[str] = mapped_column(String(50), index=True, nullable=False)
    granted_by_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    granted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DiseaseStageRecord(ClinicalBase):
    """Append-only history of doctor-recorded Parkinson's disease stages."""

    __tablename__ = "disease_stage_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    staging_system: Mapped[str] = mapped_column(
        String(50), default="hoehn_and_yahr", nullable=False
    )
    stage_value: Mapped[str] = mapped_column(String(30), nullable=False)
    clinical_notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    recorded_by_doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AuditLog(ClinicalBase):
    """Append-only log of security-relevant actions (login, logout, reads, changes)."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor_user_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    actor_role: Mapped[str] = mapped_column(String(30), nullable=False)
    action: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    resource_type: Mapped[str] = mapped_column(String(50), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(80), default="", nullable=False)
    detail: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
