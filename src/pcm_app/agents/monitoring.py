"""Bounded Monitoring Agent (descriptive personal-baseline shift review for doctors).

Strict Clinical & Privacy Boundaries:
- Triggered ONLY by the patient's assigned doctor (`require_doctor_for_patient`).
- All numerical shift calculations are performed deterministically in `monitoring/drift.py`
  using the doctor's chosen `sensitivity_pct`.
- The LLM only formats a neutral, citation-backed summary for the doctor's review queue.
- NEVER alerts patients or caregivers directly, NEVER diagnoses, NEVER suggests dosing changes.
"""

import json

from sqlalchemy.orm import Session

from pcm_app.agents.llm import LLMProvider, run_guarded_llm_call
from pcm_app.core.models import (
    AIObservation,
    Notification,
    ObservationReviewStatus,
    User,
)
from pcm_app.core.permissions import require_doctor_for_patient
from pcm_app.core.security import write_audit_log
from pcm_app.monitoring.drift import detect_personal_baseline_shifts

MONITORING_PROMPT_VERSION = "monitoring_v1.0"

MONITORING_SYSTEM_PROMPT = (
    "You are a Monitoring assistant summarizing deterministic personal-baseline comparisons "
    "for a neurologist. Present ONLY the factual numbers and confounders (medication ON/OFF "
    "state, device changes) in 2-4 brief bullets. "
    "HARD RULES: "
    "1) Never diagnose or claim disease progression. "
    "2) Never suggest medication changes or clinical actions. "
    "3) Never invent severity scores or clinical cutoffs."
)


def run_personal_baseline_monitoring_check(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
    provider: LLMProvider,
    sensitivity_pct: float = 20.0,
    redaction_terms: list[str] | None = None,
) -> tuple[AIObservation, int]:
    """Run deterministic baseline drift check and persist a doctor-only AI draft observation.

    Returns:
        (ai_observation, shift_count)
    """
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    findings, checked_ids = detect_personal_baseline_shifts(
        clinical_db,
        patient_ref_id,
        sensitivity_pct=sensitivity_pct,
    )

    cited_ids: list[str] = []
    context_lines: list[str] = [
        f"- Pseudonymized Patient Ref: {patient_ref_id[:8]}",
        (
            f"- Doctor-selected descriptive sensitivity: +/-{sensitivity_pct:.0f}% "
            "vs. personal baseline"
        ),
    ]

    if findings:
        for f in findings:
            cited_ids.extend(f.cited_measurement_ids)
            med_str = ", ".join(f.med_states_in_recent) if f.med_states_in_recent else "unsure"
            confounder = " [CONFOUNDER: device/browser changed]" if f.device_changed else ""
            context_lines.append(
                f"- {f.metric_name} ({f.module_id}): recent {f.recent_sample_count}-session "
                f"mean={f.recent_mean} {f.unit} vs. personal baseline={f.baseline_median} "
                f"{f.unit} ({f.pct_change:+.1f}%); recent med states=[{med_str}]{confounder}"
            )
    else:
        cited_ids = checked_ids[:10]
        context_lines.append(
            f"- No monitored metrics shifted by +/-{sensitivity_pct:.0f}% or more from "
            "this patient's personal baseline (or fewer than 3 valid sessions exist yet)."
        )

    user_prompt = (
        "Format the following deterministic personal-baseline monitoring check strictly "
        "for the treating doctor's review:\n" + "\n".join(context_lines)
    )

    result = run_guarded_llm_call(
        clinical_db,
        provider=provider,
        agent_name="monitoring_agent",
        prompt_version=MONITORING_PROMPT_VERSION,
        patient_ref_id=patient_ref_id,
        actor_user_id=doctor.id,
        system_prompt=MONITORING_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        extra_forbidden_terms=redaction_terms,
    )

    observation = AIObservation(
        patient_ref_id=patient_ref_id,
        agent_name="monitoring_agent",
        observation_type="baseline_drift_check",
        source_type="ai_generated",
        content_text=result.text,
        cited_measurement_ids_json=json.dumps(sorted(set(cited_ids))),
        llm_provider=result.provider,
        model_name=result.model_name,
        prompt_version=MONITORING_PROMPT_VERSION,
        review_status=ObservationReviewStatus.PENDING_REVIEW,
    )
    clinical_db.add(observation)

    # Notify ONLY the assigned doctor when descriptive shifts are detected (never patients!)
    if findings:
        metric_names = ", ".join(f.metric_name for f in findings)
        clinical_db.add(
            Notification(
                recipient_user_id=doctor.id,
                patient_ref_id=patient_ref_id,
                category="monitoring_review",
                title=(
                    f"Descriptive baseline shift for clinician review "
                    f"(Ref {patient_ref_id[:8]})"
                ),
                body=(
                    f"{len(findings)} metric(s) differed by >= {sensitivity_pct:.0f}% from "
                    f"personal baseline: {metric_names}. Review context and confounders."
                ),
                is_read=False,
            )
        )

    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="monitoring_drift_check",
        resource_type="ai_observation",
        resource_id=patient_ref_id,
        detail=(
            f"Ran baseline shift check (sensitivity={sensitivity_pct:.0f}%, "
            f"shifts_found={len(findings)}, obs={observation.id[:8]})."
        ),
    )
    return observation, len(findings)
