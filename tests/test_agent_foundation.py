"""Tests for Milestone 4 (Part 4A): PHI redactor, safety guardrails, and free LLM adapters."""

from pathlib import Path

import pytest
from sqlalchemy import select

from pcm_app.agents.guardrails import (
    PolicyViolationError,
    find_policy_violations,
    validate_agent_output,
)
from pcm_app.agents.llm import (
    LLMProvider,
    LLMResult,
    LLMUnavailableError,
    MockLLMProvider,
    OllamaLLMProvider,
    run_guarded_llm_call,
)
from pcm_app.agents.redactor import redact_phi
from pcm_app.core.database import DatabaseManager
from pcm_app.core.models import AuditLog


class _CapturingSafeProvider(LLMProvider):
    provider_name = "test_safe"
    model_name = "capture-v1"

    def __init__(self) -> None:
        self.last_user_prompt: str = ""

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResult:
        self.last_user_prompt = user_prompt
        return LLMResult(
            text=(
                "Descriptive monitoring summary: 3 valid tapping sessions recorded; "
                "median interval remained near personal baseline."
            ),
            provider=self.provider_name,
            model_name=self.model_name,
        )


class _UnsafeHallucinatingProvider(LLMProvider):
    provider_name = "test_unsafe"
    model_name = "bad-model-v1"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResult:
        return LLMResult(
            text=(
                "This confirms Parkinson's disease and progressed to stage 4. "
                "Increase your dose immediately and take 200 mg tonight."
            ),
            provider=self.provider_name,
            model_name=self.model_name,
        )


@pytest.fixture()
def clinical_db(tmp_path: Path):
    db_mgr = DatabaseManager(
        pii_database_url=f"sqlite:///{tmp_path / 'pii.db'}",
        clinical_database_url=f"sqlite:///{tmp_path / 'clinical.db'}",
    )
    db_mgr.init_tables()
    with db_mgr.ClinicalSessionLocal() as session:
        yield session
    db_mgr.dispose()


def test_phi_redactor_strips_emails_phones_dob_and_names() -> None:
    raw = (
        "Patient Alex Mercer (DOB: 1961-04-12) emailed alex.mercer@example.com "
        "and called 555-019-2834 about morning stiffness."
    )
    redacted, count = redact_phi(raw, extra_forbidden_terms=["Alex Mercer"])
    assert count >= 4
    assert "Alex Mercer" not in redacted
    assert "alex.mercer@example.com" not in redacted
    assert "555-019-2834" not in redacted
    assert "1961-04-12" not in redacted
    assert "[REDACTED_NAME]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "morning stiffness" in redacted


def test_guardrails_block_diagnosis_prescriptions_and_invented_scores() -> None:
    assert "no_diagnosis" in find_policy_violations("Results confirm Parkinson's disease.")
    assert "no_prescription_or_dosing" in find_policy_violations(
        "Please stop taking your evening pills."
    )
    assert "no_invented_risk_or_staging" in find_policy_violations(
        "Calculated a clinical risk score of 82."
    )

    with pytest.raises(PolicyViolationError) as exc_info:
        validate_agent_output("You have Parkinson's; increase your dose.")
    assert "no_diagnosis" in exc_info.value.violations
    assert "no_prescription_or_dosing" in exc_info.value.violations


def test_guardrails_allow_descriptive_monitoring_language() -> None:
    safe = (
        "Over the past 2 weeks, 4 valid finger-tapping sessions were completed. "
        "Median inter-tap interval was +9.4% vs. the patient's personal baseline "
        "during ON-state sessions (for clinician review only)."
    )
    assert validate_agent_output(safe) == safe


def test_guarded_llm_gateway_redacts_before_provider_and_audits_success(clinical_db) -> None:
    provider = _CapturingSafeProvider()
    result = run_guarded_llm_call(
        clinical_db,
        provider=provider,
        agent_name="reporting_agent",
        prompt_version="reporting_v1.0",
        patient_ref_id="ref-123",
        actor_user_id="doc-1",
        system_prompt="Summarize monitoring data only.",
        user_prompt="Note from Alex Mercer: call me at 555-123-4567; tapping count=78.",
        extra_forbidden_terms=["Alex Mercer"],
    )

    # Prove direct PII NEVER reached the LLM provider
    assert "Alex Mercer" not in provider.last_user_prompt
    assert "555-123-4567" not in provider.last_user_prompt
    assert "tapping count=78" in provider.last_user_prompt
    assert result.redactions_applied == 2

    actions = list(clinical_db.scalars(select(AuditLog.action)))
    assert "agent_llm_call" in actions


def test_guarded_llm_gateway_blocks_unsafe_output_and_audits_block(clinical_db) -> None:
    unsafe_provider = _UnsafeHallucinatingProvider()
    with pytest.raises(PolicyViolationError) as exc_info:
        run_guarded_llm_call(
            clinical_db,
            provider=unsafe_provider,
            agent_name="reporting_agent",
            prompt_version="reporting_v1.0",
            patient_ref_id="ref-999",
            actor_user_id="doc-1",
            system_prompt="Summarize monitoring data only.",
            user_prompt="- tap_count: 65",
        )

    assert "no_diagnosis" in exc_info.value.violations
    assert "no_prescription_or_dosing" in exc_info.value.violations
    assert "no_invented_risk_or_staging" in exc_info.value.violations

    actions = list(clinical_db.scalars(select(AuditLog.action)))
    assert "agent_policy_blocked" in actions


def test_mock_provider_works_offline_and_ollama_fails_cleanly_when_offline() -> None:
    mock = MockLLMProvider()
    res = mock.generate(
        system_prompt="Summarize",
        user_prompt="- Valid sessions: 3\n- Median tap_count: 72",
    )
    assert res.provider == "mock"
    assert "Valid sessions: 3" in res.text
    assert validate_agent_output(res.text)

    offline_ollama = OllamaLLMProvider(
        base_url="http://127.0.0.1:19999",
        model_name="llama3.2",
        timeout_sec=0.5,
    )
    with pytest.raises(LLMUnavailableError):
        offline_ollama.generate(system_prompt="Hi", user_prompt="Test")
