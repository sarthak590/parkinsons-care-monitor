"""Bounded Assessment Guidance Agent (accessible step-by-step capture helper).

Strict Boundaries:
- Receives ONLY non-PII task metadata and whether the previous session had a capture-quality flag.
- NEVER diagnoses, interprets symptoms, or gives medication advice.
- Falls back cleanly to deterministic plain-language instructions if Ollama is stopped
  or if a model output ever trips the clinical safety validator.
"""

from dataclasses import dataclass

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.agents.guardrails import PolicyViolationError
from pcm_app.agents.llm import LLMProvider, LLMUnavailableError, run_guarded_llm_call
from pcm_app.core.models import AssessmentAssignment, AssessmentSession

GUIDANCE_PROMPT_VERSION = "guidance_v1.0"

GUIDANCE_SYSTEM_PROMPT = (
    "You are a calm, supportive accessibility helper for a Parkinson's monitoring app. "
    "Write 3 short, plain-language bullet points helping the user prepare for a seated "
    "consumer-device assessment. Never diagnose, never give medical or medication advice, "
    "and never mention risk scores or disease progression."
)

FALLBACK_GUIDANCE: dict[str, list[str]] = {
    "daily_checkin": [
        "Take a moment to note whether your medication currently feels ON, OFF, or transitioning.",
        "Choose the fatigue, sleep, and comfort ratings that best reflect how you feel right now.",
        "Add a short note if anything unusual affected your day—your doctor will review it.",
    ],
    "finger_tapping": [
        "Sit comfortably with your phone or laptop resting steadily on a flat surface or lap.",
        "Tap LEFT and RIGHT alternately at a comfortable, steady pace for 20 seconds.",
        "Do not worry about perfection—pause and reset if you get interrupted.",
    ],
    "voice_phonation": [
        "Sit in a quiet room and hold your device about 15–20 cm from your mouth.",
        "Take a relaxed breath and say a steady 'Aaaah' at a comfortable volume for 5 seconds.",
        "If there is loud background noise, feel free to re-record before saving.",
    ],
}

QUALITY_COACHING_TIPS: dict[str, str] = {
    "low_tap_count": (
        "Tip from your last session: try resting your forearm on a table so taps register cleanly."
    ),
    "too_short": (
        "Tip from your last session: aim to hold the steady 'Aaaah' sound for at least 3–5 seconds."
    ),
    "low_signal_or_noisy": (
        "Tip from your last session: move to a quieter spot and speak slightly closer to the mic."
    ),
}


@dataclass(frozen=True)
class GuidanceAdvice:
    text: str
    quality_tip: str | None
    provider: str
    model_name: str
    used_fallback: bool


def get_assessment_guidance(
    clinical_db: Session,
    *,
    provider: LLMProvider,
    assignment: AssessmentAssignment,
    actor_user_id: str,
    is_caregiver_assisted: bool,
) -> GuidanceAdvice:
    """Return safe, plain-language setup guidance tailored to the task and prior quality flag."""
    last_session = clinical_db.scalar(
        select(AssessmentSession)
        .where(
            AssessmentSession.patient_ref_id == assignment.patient_ref_id,
            AssessmentSession.module_id == assignment.module_id,
        )
        .order_by(desc(AssessmentSession.completed_at))
        .limit(1)
    )
    quality_tip = (
        QUALITY_COACHING_TIPS.get(last_session.quality_flag)
        if last_session and last_session.quality_flag != "valid"
        else None
    )

    fallback_bullets = FALLBACK_GUIDANCE.get(
        assignment.module_id,
        ["Sit comfortably and follow the on-screen prompts at your own pace."],
    )
    fallback_text = "\n".join(f"- {line}" for line in fallback_bullets)

    # In mock mode, return crisp task-specific guidance without generic summary boilerplate
    if provider.provider_name == "mock":
        return GuidanceAdvice(
            text=fallback_text,
            quality_tip=quality_tip,
            provider="mock",
            model_name=provider.model_name,
            used_fallback=False,
        )

    role_context = "caregiver assisting a patient" if is_caregiver_assisted else "patient"
    user_prompt = (
        f"Prepare 3 brief setup tips for a {role_context} doing module '{assignment.module_id}'.\n"
        f"- Seated only: {assignment.seated_only}\n"
        f"- Caregiver assistance level: {assignment.caregiver_assistance_level}\n"
        f"- Safety note: {assignment.safety_notes or 'Stay seated and comfortable.'}\n"
    )
    if quality_tip:
        user_prompt += f"- Prior capture quality coaching: {quality_tip}\n"

    try:
        result = run_guarded_llm_call(
            clinical_db,
            provider=provider,
            agent_name="assessment_guidance_agent",
            prompt_version=GUIDANCE_PROMPT_VERSION,
            patient_ref_id=assignment.patient_ref_id,
            actor_user_id=actor_user_id,
            system_prompt=GUIDANCE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        return GuidanceAdvice(
            text=result.text,
            quality_tip=quality_tip,
            provider=result.provider,
            model_name=result.model_name,
            used_fallback=False,
        )
    except (LLMUnavailableError, PolicyViolationError):
        return GuidanceAdvice(
            text=fallback_text,
            quality_tip=quality_tip,
            provider="deterministic_fallback",
            model_name="static-guide-v1",
            used_fallback=True,
        )
