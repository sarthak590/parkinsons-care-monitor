"""SQLAlchemy ORM models split across the PII DB and the Clinical DB."""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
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


class ProtocolReviewStatus(StrEnum):
    DRAFT = "draft_pending_clinical_review"
    APPROVED = "clinician_approved"
    RETIRED = "retired"


class AssignmentStatus(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class AssessmentProtocol(ClinicalBase):
    """Versioned stage-to-assessment rule set requiring explicit clinician approval."""

    __tablename__ = "assessment_protocols"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    protocol_key: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    version: Mapped[str] = mapped_column(String(30), nullable=False)
    staging_system: Mapped[str] = mapped_column(
        String(50), default="hoehn_and_yahr", nullable=False
    )
    clinical_review_status: Mapped[str] = mapped_column(
        String(40), default=ProtocolReviewStatus.DRAFT, index=True, nullable=False
    )
    rules_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_by_doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    approved_by_doctor_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True
    )
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AssessmentAssignment(ClinicalBase):
    """Scheduled consumer-device assessment assigned to a pseudonymized patient."""

    __tablename__ = "assessment_assignments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    protocol_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("assessment_protocols.id"), nullable=False
    )
    stage_value_snapshot: Mapped[str] = mapped_column(String(50), nullable=False)
    module_id: Mapped[str] = mapped_column(String(50), index=True, nullable=False)
    frequency_per_week: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    require_medication_state_tag: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    seated_only: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    caregiver_assistance_level: Mapped[str] = mapped_column(
        String(20), default="optional", nullable=False
    )
    safety_notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), default=AssignmentStatus.PENDING, index=True, nullable=False
    )
    assigned_by_doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    due_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AssessmentSession(ClinicalBase):
    """Timestamped record of a completed consumer-device assessment session."""

    __tablename__ = "assessment_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    assignment_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("assessment_assignments.id"), index=True, nullable=True
    )
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    module_id: Mapped[str] = mapped_column(String(50), index=True, nullable=False)
    completed_by_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    assisted_by_caregiver_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True
    )
    medication_state: Mapped[str] = mapped_column(String(30), default="unsure", nullable=False)
    device_metadata: Mapped[str] = mapped_column(String(200), default="", nullable=False)
    quality_flag: Mapped[str] = mapped_column(String(30), default="valid", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )


class DerivedMeasurement(ClinicalBase):
    """Structured quantitative metric extracted from an assessment session."""

    __tablename__ = "derived_measurements"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("assessment_sessions.id"), index=True, nullable=False
    )
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    module_id: Mapped[str] = mapped_column(String(50), index=True, nullable=False)
    metric_name: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(30), nullable=False)
    quality_flag: Mapped[str] = mapped_column(String(30), default="valid", nullable=False)
    pipeline_version: Mapped[str] = mapped_column(String(40), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )


class PatientBaseline(ClinicalBase):
    """Per-patient personal baseline computed from early valid sessions (no global cutoffs)."""

    __tablename__ = "patient_baselines"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    module_id: Mapped[str] = mapped_column(String(50), index=True, nullable=False)
    metric_name: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    unit: Mapped[str] = mapped_column(String(30), nullable=False)
    baseline_median: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_iqr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ClinicalNote(ClinicalBase):
    """Append-only doctor-authored clinical notes (strictly separated from AI outputs)."""

    __tablename__ = "clinical_notes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    author_doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(
        String(30), default="clinician_authored", nullable=False
    )
    note_text: Mapped[str] = mapped_column(Text, nullable=False)
    share_with_patient: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )


class RawMediaRecord(ClinicalBase):
    """Tracks optional consented raw media blobs with strict automatic TTL expiration."""

    __tablename__ = "raw_media_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("assessment_sessions.id"), index=True, nullable=False
    )
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    file_path: Mapped[str] = mapped_column(String(300), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(60), default="audio/wav", nullable=False)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    purged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ObservationReviewStatus(StrEnum):
    PENDING_REVIEW = "pending_review"
    ACKNOWLEDGED = "acknowledged"
    DISMISSED = "dismissed"


class AIObservation(ClinicalBase):
    """AI-generated draft summaries and observations (strictly separate from ClinicalNote).

    Unreviewed drafts must NEVER be surfaced directly to patients/caregivers as clinical findings.
    """

    __tablename__ = "ai_observations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    agent_name: Mapped[str] = mapped_column(String(60), index=True, nullable=False)
    observation_type: Mapped[str] = mapped_column(String(50), nullable=False)
    source_type: Mapped[str] = mapped_column(String(30), default="ai_generated", nullable=False)
    content_text: Mapped[str] = mapped_column(Text, nullable=False)
    cited_measurement_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    llm_provider: Mapped[str] = mapped_column(String(30), nullable=False)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(40), nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(30), default=ObservationReviewStatus.PENDING_REVIEW, index=True, nullable=False
    )
    reviewed_by_doctor_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )


class MedicationAdherenceStatus(StrEnum):
    TAKEN = "taken"
    DELAYED = "delayed"
    SKIPPED = "skipped"


class MedicationSchedule(ClinicalBase):
    """Human-entered medication reminder schedule (NEVER created/modified by AI agents)."""

    __tablename__ = "medication_schedules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    medication_label: Mapped[str] = mapped_column(String(140), nullable=False)
    dose_note: Mapped[str] = mapped_column(String(240), default="", nullable=False)
    scheduled_time_local: Mapped[str] = mapped_column(String(10), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True, nullable=False)
    created_by_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    created_by_role: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class MedicationLog(ClinicalBase):
    """Append-only adherence log recording taken/delayed/skipped medication reminders."""

    __tablename__ = "medication_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    schedule_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("medication_schedules.id"), index=True, nullable=False
    )
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    logged_by_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    logged_by_role: Mapped[str] = mapped_column(String(20), nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    logged_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )


class CareMessage(ClinicalBase):
    """Append-only Doctor-Patient-Caregiver communication message."""

    __tablename__ = "care_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    sender_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=False
    )
    sender_role: Mapped[str] = mapped_column(String(20), nullable=False)
    message_type: Mapped[str] = mapped_column(String(40), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )


class Notification(ClinicalBase):
    """In-app notification for doctors, patients, and consented caregivers."""

    __tablename__ = "notifications"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    recipient_user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id"), index=True, nullable=False
    )
    patient_ref_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patient_profiles.patient_ref_id"), index=True, nullable=False
    )
    category: Mapped[str] = mapped_column(String(40), nullable=False)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    body: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )
