"""Bounded Care Coordination Agent (organizes caregiver observations & adherence logs).

Strict Clinical & Privacy Boundaries:
- Triggered ONLY by the patient's assigned doctor (`require_doctor_for_patient`).
- Reads ONLY pseudonymized care messages & 14-day medication adherence counts from `clinical.db`.
- NEVER alters medication schedules, NEVER diagnoses, NEVER sends unapproved messages to patients.
- Persists output strictly in `ai_observations` (`agent_name="care_coordination_agent"`,
  `source_type="ai_generated"`, `review_status="pending_review"`).
"""

import json

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.agents.llm import LLMProvider, run_guarded_llm_call
from pcm_app.coordination.medications import compute_adherence_summary
from pcm_app.core.models import (
    AIObservation,
    CareMessage,
    ObservationReviewStatus,
    User,
)
from pcm_app.core.permissions import require_doctor_for_patient
from pcm_app.core.security import write_audit_log

COORDINATION_PROMPT_VERSION = "coordination_v1.0"

COORDINATION_SYSTEM_PROMPT = (
    "You are a Care Coordination assistant organizing recent caregiver observations, "
    "patient messages, and medication reminder logs for a neurologist's review inbox. "
    "Group the key logistical themes in 3-5 concise bullets. "
    "HARD RULES: "
    "1) Never diagnose or speculate on disease progression. "
    "2) Never recommend medication changes or dosing adjustments. "
    "3) Stick strictly to the logged observations and adherence counts provided."
)


def generate_care_coordination_digest(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
    provider: LLMProvider,
    redaction_terms: list[str] | None = None,
) -> AIObservation:
    """Summarize caregiver observations & adherence counts into an AI draft for doctor review."""
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    messages = list(
        clinical_db.scalars(
            select(CareMessage)
            .where(CareMessage.patient_ref_id == patient_ref_id)
            .order_by(desc(CareMessage.created_at))
            .limit(12)
        )
    )
    adherence = compute_adherence_summary(clinical_db, patient_ref_id, days=14)

    context_lines: list[str] = [
        f"- Pseudonymized Patient Ref: {patient_ref_id[:8]}",
        (
            f"- 14-day medication reminder logs: total={adherence.total_logs}, "
            f"taken={adherence.taken_count}, delayed={adherence.delayed_count}, "
            f"skipped={adherence.skipped_count}"
        ),
    ]
    if adherence.adherence_pct is not None:
        context_lines.append(
            f"- Logged taken/delayed rate over 14 days: {adherence.adherence_pct}%"
        )

    for msg in messages:
        context_lines.append(f"- [{msg.message_type}] {msg.body}")

    if not messages:
        context_lines.append("- No care-team messages or caregiver observations logged yet.")

    user_prompt = (
        "Organize the following pseudonymized care coordination logs and observations "
        "for the treating doctor's review:\n" + "\n".join(context_lines)
    )

    result = run_guarded_llm_call(
        clinical_db,
        provider=provider,
        agent_name="care_coordination_agent",
        prompt_version=COORDINATION_PROMPT_VERSION,
        patient_ref_id=patient_ref_id,
        actor_user_id=doctor.id,
        system_prompt=COORDINATION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        extra_forbidden_terms=redaction_terms,
    )

    cited_msg_ids = [m.id for m in messages]
    observation = AIObservation(
        patient_ref_id=patient_ref_id,
        agent_name="care_coordination_agent",
        observation_type="care_coordination_digest",
        source_type="ai_generated",
        content_text=result.text,
        cited_measurement_ids_json=json.dumps(cited_msg_ids),
        llm_provider=result.provider,
        model_name=result.model_name,
        prompt_version=COORDINATION_PROMPT_VERSION,
        review_status=ObservationReviewStatus.PENDING_REVIEW,
    )
    clinical_db.add(observation)
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="care_digest_generated",
        resource_type="ai_observation",
        resource_id=patient_ref_id,
        detail=(
            f"Generated care coordination digest {observation.id[:8]} via "
            f"{result.provider}/{result.model_name} across {len(messages)} message(s)."
        ),
    )
    return observation
