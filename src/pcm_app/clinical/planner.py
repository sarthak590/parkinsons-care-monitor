"""Deterministic Stage-Aware Assessment Planning Engine (Zero LLM).

Clinical Governance Rules:
1. Stage-to-assessment protocols start as `draft_pending_clinical_review`.
2. Unapproved draft protocols can NEVER generate patient assignments.
3. Only a doctor can review, approve, and activate a protocol version.
4. Assignment generation is 100% deterministic from the patient's latest
   doctor-recorded stage and the active clinician-approved protocol.
"""

import json
import re
from datetime import timedelta
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.clinical.service import get_latest_stage
from pcm_app.core.models import (
    AssessmentAssignment,
    AssessmentProtocol,
    AssignmentStatus,
    ProtocolReviewStatus,
    User,
    UserRole,
    utc_now,
)
from pcm_app.core.permissions import require_doctor_for_patient, require_role
from pcm_app.core.security import write_audit_log

MODULE_LABELS: dict[str, str] = {
    "daily_checkin": "Daily Medication & Symptom Check-In",
    "finger_tapping": "Touchscreen Finger-Tapping (20s Seated)",
    "voice_phonation": "Sustained Voice Phonation (5s Seated)",
    "spiral_drawing": "Touchscreen Spiral Drawing (Future)",
}


class ModuleRule(BaseModel):
    module_id: Literal["daily_checkin", "finger_tapping", "voice_phonation", "spiral_drawing"]
    frequency_per_week: int = Field(ge=0, le=14)
    require_medication_state_tag: bool = True
    seated_only: bool = True


class StageRule(BaseModel):
    stage_code: str
    stage_label: str
    caregiver_assistance_level: Literal["optional", "recommended", "required"]
    allowed_modules: list[ModuleRule]
    safety_exclusions: list[str] = Field(default_factory=list)


class ProtocolRulesDocument(BaseModel):
    safety_notice: str
    stage_rules: list[StageRule] = Field(min_length=1)


DEFAULT_DRAFT_PROTOCOL_RULES = ProtocolRulesDocument(
    safety_notice=(
        "DRAFT TEMPLATE PENDING CLINICIAN REVIEW. Customize and approve before "
        "using to organize patient assessment workflows. Contains no diagnostic "
        "thresholds or treatment rules."
    ),
    stage_rules=[
        StageRule(
            stage_code="HY_1",
            stage_label="Hoehn & Yahr Stage 1 (Unilateral)",
            caregiver_assistance_level="optional",
            allowed_modules=[
                ModuleRule(module_id="daily_checkin", frequency_per_week=3),
                ModuleRule(module_id="finger_tapping", frequency_per_week=2),
                ModuleRule(module_id="voice_phonation", frequency_per_week=2),
            ],
            safety_exclusions=[
                "Seated consumer-device tasks only; no unsupervised balance tests."
            ],
        ),
        StageRule(
            stage_code="HY_1_5",
            stage_label="Hoehn & Yahr Stage 1.5",
            caregiver_assistance_level="optional",
            allowed_modules=[
                ModuleRule(module_id="daily_checkin", frequency_per_week=3),
                ModuleRule(module_id="finger_tapping", frequency_per_week=2),
                ModuleRule(module_id="voice_phonation", frequency_per_week=2),
            ],
            safety_exclusions=[
                "Seated consumer-device tasks only; no unsupervised balance tests."
            ],
        ),
        StageRule(
            stage_code="HY_2",
            stage_label="Hoehn & Yahr Stage 2 (Bilateral without balance impairment)",
            caregiver_assistance_level="optional",
            allowed_modules=[
                ModuleRule(module_id="daily_checkin", frequency_per_week=3),
                ModuleRule(module_id="finger_tapping", frequency_per_week=2),
                ModuleRule(module_id="voice_phonation", frequency_per_week=2),
            ],
            safety_exclusions=[
                "Seated tasks only; prompt for medication ON/OFF state every session."
            ],
        ),
        StageRule(
            stage_code="HY_2_5",
            stage_label="Hoehn & Yahr Stage 2.5 (Mild postural instability)",
            caregiver_assistance_level="recommended",
            allowed_modules=[
                ModuleRule(module_id="daily_checkin", frequency_per_week=3),
                ModuleRule(module_id="finger_tapping", frequency_per_week=2),
                ModuleRule(module_id="voice_phonation", frequency_per_week=2),
            ],
            safety_exclusions=[
                "Seated tasks strictly enforced; standing/walking tasks excluded due to fall risk."
            ],
        ),
        StageRule(
            stage_code="HY_3",
            stage_label="Hoehn & Yahr Stage 3 (Postural instability; independent)",
            caregiver_assistance_level="recommended",
            allowed_modules=[
                ModuleRule(module_id="daily_checkin", frequency_per_week=3),
                ModuleRule(module_id="finger_tapping", frequency_per_week=1),
                ModuleRule(module_id="voice_phonation", frequency_per_week=2),
            ],
            safety_exclusions=[
                "Seated tasks strictly enforced; caregiver setup recommended; no gait tasks."
            ],
        ),
        StageRule(
            stage_code="HY_4",
            stage_label="Hoehn & Yahr Stage 4 (Severe disability)",
            caregiver_assistance_level="recommended",
            allowed_modules=[
                ModuleRule(module_id="daily_checkin", frequency_per_week=3),
                ModuleRule(module_id="finger_tapping", frequency_per_week=1),
                ModuleRule(module_id="voice_phonation", frequency_per_week=1),
            ],
            safety_exclusions=[
                "Low-fatigue seated tasks only; prioritize caregiver-assisted check-ins."
            ],
        ),
        StageRule(
            stage_code="HY_5",
            stage_label="Hoehn & Yahr Stage 5 (Wheelchair/bed-bound unless aided)",
            caregiver_assistance_level="required",
            allowed_modules=[
                ModuleRule(module_id="daily_checkin", frequency_per_week=3),
            ],
            safety_exclusions=[
                "Caregiver-assisted daily check-in only; motor tapping optional/excluded "
                "to minimize patient fatigue; no mobility tasks."
            ],
        ),
    ],
)


def normalize_stage_code(stage_value: str) -> str:
    """Convert a doctor-entered Hoehn & Yahr stage string into a canonical rule key.

    Examples:
        'Stage 2' -> 'HY_2'
        'Stage 2 (Demo Placeholder)' -> 'HY_2'
        'Stage 1.5' -> 'HY_1_5'
        'HY_3' -> 'HY_3'
    """
    cleaned = stage_value.strip().upper()
    if re.fullmatch(r"HY_[1-5](?:_5)?", cleaned):
        return cleaned
    match = re.search(r"([1-5](?:\.5)?)", cleaned)
    if not match:
        raise ValueError(
            f"Could not map disease stage '{stage_value}' to a Hoehn & Yahr stage code."
        )
    numeric = match.group(1).replace(".", "_")
    return f"HY_{numeric}"


def parse_protocol_rules(protocol: AssessmentProtocol) -> ProtocolRulesDocument:
    """Validate and parse the JSON rules stored on an AssessmentProtocol."""
    return ProtocolRulesDocument.model_validate(json.loads(protocol.rules_json))


def ensure_default_draft_protocol(clinical_db: Session) -> AssessmentProtocol | None:
    """Create the latest sample DRAFT protocol (`v0.2-draft`) if not already present.

    The seeded protocol is ALWAYS left in `draft_pending_clinical_review` status.
    """
    existing = clinical_db.scalar(
        select(AssessmentProtocol.id).where(
            AssessmentProtocol.protocol_key == "hoehn-yahr-consumer-default",
            AssessmentProtocol.version == "v0.2-draft",
        )
    )
    if existing is not None:
        return None
    first_doctor = clinical_db.scalar(
        select(User).where(User.role == UserRole.DOCTOR).limit(1)
    )
    if first_doctor is None:
        return None

    protocol = AssessmentProtocol(
        protocol_key="hoehn-yahr-consumer-default",
        version="v0.2-draft",
        staging_system="hoehn_and_yahr",
        clinical_review_status=ProtocolReviewStatus.DRAFT,
        rules_json=DEFAULT_DRAFT_PROTOCOL_RULES.model_dump_json(indent=2),
        created_by_doctor_id=first_doctor.id,
    )
    clinical_db.add(protocol)
    clinical_db.commit()
    return protocol


def list_protocols(clinical_db: Session) -> list[AssessmentProtocol]:
    return list(
        clinical_db.scalars(
            select(AssessmentProtocol).order_by(desc(AssessmentProtocol.created_at))
        )
    )


def get_active_approved_protocol(
    clinical_db: Session,
    staging_system: str = "hoehn_and_yahr",
) -> AssessmentProtocol | None:
    """Return the currently active `clinician_approved` protocol, or None."""
    return clinical_db.scalar(
        select(AssessmentProtocol)
        .where(
            AssessmentProtocol.staging_system == staging_system,
            AssessmentProtocol.clinical_review_status == ProtocolReviewStatus.APPROVED,
        )
        .order_by(desc(AssessmentProtocol.approved_at))
        .limit(1)
    )


def approve_protocol(
    clinical_db: Session,
    *,
    doctor: User,
    protocol_id: str,
    clinician_acknowledgement: bool,
) -> AssessmentProtocol:
    """Explicitly approve a draft stage protocol after doctor review."""
    require_role(doctor, {UserRole.DOCTOR})
    if not clinician_acknowledgement:
        raise ValueError(
            "You must confirm clinical review acknowledgement before approving a protocol."
        )

    protocol = clinical_db.get(AssessmentProtocol, protocol_id)
    if protocol is None:
        raise ValueError("Protocol not found.")

    # Validate rules structure before allowing activation
    parse_protocol_rules(protocol)

    # Retire any previously approved protocol for the same staging system
    prev_approved = list(
        clinical_db.scalars(
            select(AssessmentProtocol).where(
                AssessmentProtocol.staging_system == protocol.staging_system,
                AssessmentProtocol.clinical_review_status == ProtocolReviewStatus.APPROVED,
                AssessmentProtocol.id != protocol.id,
            )
        )
    )
    for old in prev_approved:
        old.clinical_review_status = ProtocolReviewStatus.RETIRED

    protocol.clinical_review_status = ProtocolReviewStatus.APPROVED
    protocol.approved_by_doctor_id = doctor.id
    protocol.approved_at = utc_now()
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="protocol_approved",
        resource_type="assessment_protocol",
        resource_id=protocol.id,
        detail=(
            f"Doctor approved protocol '{protocol.protocol_key}' ({protocol.version}) "
            f"for {protocol.staging_system}."
        ),
    )
    return protocol


def list_patient_assignments(
    clinical_db: Session,
    patient_ref_id: str,
) -> list[AssessmentAssignment]:
    return list(
        clinical_db.scalars(
            select(AssessmentAssignment)
            .where(AssessmentAssignment.patient_ref_id == patient_ref_id)
            .order_by(desc(AssessmentAssignment.created_at))
        )
    )


def generate_stage_assignments_for_patient(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
) -> list[AssessmentAssignment]:
    """Deterministically generate assignments from the active approved protocol + latest stage."""
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    latest_stage = get_latest_stage(clinical_db, patient_ref_id)
    if latest_stage is None:
        raise ValueError(
            "Cannot plan assessments yet: record the patient's Parkinson's disease stage first."
        )

    approved_protocol = get_active_approved_protocol(
        clinical_db, staging_system=latest_stage.staging_system
    )
    if approved_protocol is None:
        raise ValueError(
            "No clinician-approved stage protocol is active. Review and approve a protocol "
            "under 'Stage Protocols' before generating patient assignments."
        )

    stage_code = normalize_stage_code(latest_stage.stage_value)
    rules_doc = parse_protocol_rules(approved_protocol)
    matched_rule = next(
        (rule for rule in rules_doc.stage_rules if rule.stage_code == stage_code),
        None,
    )
    if matched_rule is None:
        raise ValueError(
            f"Active protocol '{approved_protocol.protocol_key}' has no rule for '{stage_code}'."
        )

    # Avoid duplicating already-pending assignments for the same module
    existing_pending_modules = set(
        clinical_db.scalars(
            select(AssessmentAssignment.module_id).where(
                AssessmentAssignment.patient_ref_id == patient_ref_id,
                AssessmentAssignment.status == AssignmentStatus.PENDING,
            )
        )
    )

    created: list[AssessmentAssignment] = []
    now = utc_now()
    safety_summary = " ".join(matched_rule.safety_exclusions)

    for mod in matched_rule.allowed_modules:
        if mod.frequency_per_week <= 0 or mod.module_id in existing_pending_modules:
            continue
        due_days = max(1, round(7 / mod.frequency_per_week))
        assignment = AssessmentAssignment(
            patient_ref_id=patient_ref_id,
            protocol_id=approved_protocol.id,
            stage_value_snapshot=latest_stage.stage_value,
            module_id=mod.module_id,
            frequency_per_week=mod.frequency_per_week,
            require_medication_state_tag=mod.require_medication_state_tag,
            seated_only=mod.seated_only,
            caregiver_assistance_level=matched_rule.caregiver_assistance_level,
            safety_notes=safety_summary,
            status=AssignmentStatus.PENDING,
            assigned_by_doctor_id=doctor.id,
            due_at=now + timedelta(days=due_days),
        )
        clinical_db.add(assignment)
        created.append(assignment)

    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="stage_assignments_generated",
        resource_type="patient_profile",
        resource_id=patient_ref_id,
        detail=(
            f"Generated {len(created)} assignment(s) for {stage_code} using approved "
            f"protocol '{approved_protocol.protocol_key}' ({approved_protocol.version})."
        ),
    )
    return created
