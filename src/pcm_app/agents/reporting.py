"""Bounded Doctor Reporting Agent (citation-backed pre-visit draft summaries).

Strict Clinical & Privacy Boundaries:
- Accessible ONLY to the patient's assigned doctor (`require_doctor_for_patient`).
- Reads ONLY pseudonymized records from `clinical.db` (plus optional redaction terms
  so accidental patient names inside free-text notes are stripped before LLM calls).
- Writes strictly to `ai_observations` (`source_type="ai_generated"`,
  `review_status="pending_review"`), NEVER to `clinical_notes`.
- Every summary stores `cited_measurement_ids_json` grounding its data points.
"""

import json
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.agents.llm import LLMProvider, run_guarded_llm_call
from pcm_app.clinical.service import get_latest_stage
from pcm_app.core.models import (
    AIObservation,
    AssessmentSession,
    DerivedMeasurement,
    ObservationReviewStatus,
    User,
    utc_now,
)
from pcm_app.core.permissions import require_doctor_for_patient
from pcm_app.core.security import write_audit_log
from pcm_app.monitoring.service import build_patient_trend_views

REPORTING_PROMPT_VERSION = "reporting_v1.0"

REPORTING_SYSTEM_PROMPT = (
    "You are an AI assistant preparing a brief, objective pre-visit monitoring summary "
    "for a neurologist reviewing a Parkinson's patient's home-monitoring measurements. "
    "Summarize ONLY the provided facts using concise bullet points. "
    "HARD RULES: "
    "1) Do NOT diagnose or confirm any medical condition. "
    "2) Do NOT suggest medication changes, doses, or treatments. "
    "3) Do NOT invent risk scores, severity scores, or clinical thresholds. "
    "4) Clearly note medication ON/OFF context and data quality limitations."
)


@dataclass
class ObservationView:
    observation: AIObservation
    cited_ids: list[str]


def generate_doctor_previsit_summary(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
    provider: LLMProvider,
    redaction_terms: list[str] | None = None,
) -> AIObservation:
    """Generate a citation-backed AI draft summary stored in `ai_observations` for doctor review."""
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    latest_stage = get_latest_stage(clinical_db, patient_ref_id)
    sessions = list(
        clinical_db.scalars(
            select(AssessmentSession)
            .where(AssessmentSession.patient_ref_id == patient_ref_id)
            .order_by(desc(AssessmentSession.completed_at))
            .limit(20)
        )
    )
    measurements = list(
        clinical_db.scalars(
            select(DerivedMeasurement)
            .where(DerivedMeasurement.patient_ref_id == patient_ref_id)
            .order_by(desc(DerivedMeasurement.recorded_at))
            .limit(40)
        )
    )
    trends = build_patient_trend_views(clinical_db, patient_ref_id)

    cited_ids = [m.id for m in measurements[:20]]
    med_counts = Counter(s.medication_state for s in sessions)
    quality_counts = Counter(s.quality_flag for s in sessions)
    assisted_count = sum(1 for s in sessions if s.assisted_by_caregiver_id)

    context_lines: list[str] = [
        f"- Pseudonymized Patient Ref: {patient_ref_id[:8]}",
        (
            f"- Latest doctor-recorded stage: {latest_stage.stage_value}"
            if latest_stage
            else "- Latest doctor-recorded stage: Not recorded yet"
        ),
        f"- Total recent sessions analyzed: {len(sessions)} (caregiver-assisted: {assisted_count})",
    ]
    if med_counts:
        med_str = ", ".join(f"{k}={v}" for k, v in sorted(med_counts.items()))
        context_lines.append(f"- Self-reported medication states across sessions: {med_str}")
    if quality_counts:
        q_str = ", ".join(f"{k}={v}" for k, v in sorted(quality_counts.items()))
        context_lines.append(f"- Capture quality flags: {q_str}")

    for tv in trends:
        if tv.point_count > 0:
            device_note = " [device/browser changed across sessions]" if tv.device_changed else ""
            context_lines.append(
                f"- {tv.title}: {tv.point_count} valid session(s), latest={tv.latest_value} "
                f"{tv.unit}, {tv.descriptive_delta}{device_note}"
            )

    recent_notes = [s.notes.strip() for s in sessions if s.notes.strip()][:5]
    for note in recent_notes:
        context_lines.append(f"- Session note: {note}")

    if cited_ids:
        context_lines.append(f"- Grounded measurement citations: {len(cited_ids)} record(s)")

    user_prompt = (
        "Summarize the following pseudonymized longitudinal monitoring data for the "
        "treating doctor's upcoming review:\n" + "\n".join(context_lines)
    )

    result = run_guarded_llm_call(
        clinical_db,
        provider=provider,
        agent_name="reporting_agent",
        prompt_version=REPORTING_PROMPT_VERSION,
        patient_ref_id=patient_ref_id,
        actor_user_id=doctor.id,
        system_prompt=REPORTING_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        extra_forbidden_terms=redaction_terms,
    )

    observation = AIObservation(
        patient_ref_id=patient_ref_id,
        agent_name="reporting_agent",
        observation_type="pre_visit_summary",
        source_type="ai_generated",
        content_text=result.text,
        cited_measurement_ids_json=json.dumps(cited_ids),
        llm_provider=result.provider,
        model_name=result.model_name,
        prompt_version=REPORTING_PROMPT_VERSION,
        review_status=ObservationReviewStatus.PENDING_REVIEW,
    )
    clinical_db.add(observation)
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="ai_summary_generated",
        resource_type="ai_observation",
        resource_id=patient_ref_id,
        detail=(
            f"Generated AI draft {observation.id[:8]} via {result.provider}/{result.model_name} "
            f"citing {len(cited_ids)} measurement(s)."
        ),
    )
    return observation


def review_ai_observation(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
    observation_id: str,
    decision: str,
) -> AIObservation:
    """Doctor explicitly acknowledges or dismisses an AI-generated draft observation."""
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    if decision not in {
        ObservationReviewStatus.ACKNOWLEDGED.value,
        ObservationReviewStatus.DISMISSED.value,
    }:
        raise ValueError("Review decision must be 'acknowledged' or 'dismissed'.")

    obs = clinical_db.get(AIObservation, observation_id)
    if obs is None or obs.patient_ref_id != patient_ref_id:
        raise ValueError("AI observation not found for this patient.")

    obs.review_status = decision
    obs.reviewed_by_doctor_id = doctor.id
    obs.reviewed_at = utc_now()
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="ai_observation_reviewed",
        resource_type="ai_observation",
        resource_id=patient_ref_id,
        detail=f"Doctor marked AI draft {obs.id[:8]} as '{decision}'.",
    )
    return obs


def list_patient_ai_observations(
    clinical_db: Session,
    patient_ref_id: str,
    limit: int = 10,
) -> list[ObservationView]:
    rows = list(
        clinical_db.scalars(
            select(AIObservation)
            .where(AIObservation.patient_ref_id == patient_ref_id)
            .order_by(desc(AIObservation.created_at))
            .limit(limit)
        )
    )
    views: list[ObservationView] = []
    for row in rows:
        try:
            cited = json.loads(row.cited_measurement_ids_json)
            if not isinstance(cited, list):
                cited = []
        except json.JSONDecodeError:
            cited = []
        views.append(ObservationView(observation=row, cited_ids=cited))
    return views
