"""Free pluggable LLM adapters (Offline Mock + Local Ollama) & guarded execution gateway.

- Default (`LLM_PROVIDER=mock`): $0, zero downloads, deterministic offline output.
- Local AI (`LLM_PROVIDER=ollama`): $0, runs open-weights models locally on your computer
  via Ollama (`http://127.0.0.1:11434`) so patient context never leaves your machine.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx
from sqlalchemy.orm import Session

from pcm_app.agents.guardrails import PolicyViolationError, validate_agent_output
from pcm_app.agents.redactor import redact_phi
from pcm_app.config import Settings
from pcm_app.core.security import write_audit_log


class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM runtime (e.g., local Ollama) cannot be reached."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str
    model_name: str
    redactions_applied: int = 0


class LLMProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResult:
        """Generate text from a redacted, bounded prompt."""


class MockLLMProvider(LLMProvider):
    """Deterministic offline mock provider ($0, zero download, instant tests)."""

    provider_name = "mock"
    model_name = "deterministic-mock-v1"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResult:
        # Preserve only grounded bullet lines from the structured context without inventing facts.
        lines = [line.strip() for line in user_prompt.splitlines() if line.strip()]
        grounded_bullets = [line for line in lines if line.startswith("- ")][:10]
        if grounded_bullets:
            body = "\n".join(grounded_bullets)
        else:
            body = "- Structured monitoring context received for review."

        text = (
            "AI-Generated Draft Summary (For Clinician Review — Not a Clinical Diagnosis):\n"
            f"{body}\n"
            "Note: This summary reflects recorded monitoring measurements only. "
            "Clinical interpretation and care decisions remain with the treating doctor."
        )
        return LLMResult(
            text=text,
            provider=self.provider_name,
            model_name=self.model_name,
        )


class OllamaLLMProvider(LLMProvider):
    """Free, private local LLM provider powered by Ollama on localhost."""

    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "llama3.2",
        timeout_sec: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_sec = timeout_sec

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResult:
        endpoint = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        try:
            response = httpx.post(endpoint, json=payload, timeout=self.timeout_sec)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMUnavailableError(
                f"Could not reach local Ollama at {self.base_url} (model '{self.model_name}'): "
                f"{exc}. Start Ollama or switch LLM_PROVIDER=mock in .env."
            ) from exc

        output = str(data.get("response", "")).strip()
        if not output:
            raise LLMUnavailableError("Local Ollama returned an empty response.")

        return LLMResult(
            text=output,
            provider=self.provider_name,
            model_name=self.model_name,
        )


def get_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured free LLM adapter from application settings."""
    choice = settings.llm_provider.strip().lower()
    if choice == "ollama":
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_model,
        )
    return MockLLMProvider()


def run_guarded_llm_call(
    clinical_db: Session,
    *,
    provider: LLMProvider,
    agent_name: str,
    prompt_version: str,
    patient_ref_id: str,
    actor_user_id: str | None,
    system_prompt: str,
    user_prompt: str,
    extra_forbidden_terms: list[str] | None = None,
) -> LLMResult:
    """Central safe LLM gateway: redact PHI -> generate -> validate safety -> audit log."""
    redacted_prompt, redaction_count = redact_phi(
        user_prompt, extra_forbidden_terms=extra_forbidden_terms
    )

    raw_result = provider.generate(
        system_prompt=system_prompt,
        user_prompt=redacted_prompt,
    )

    try:
        safe_text = validate_agent_output(raw_result.text)
    except PolicyViolationError as exc:
        write_audit_log(
            clinical_db,
            actor_user_id=actor_user_id,
            actor_role=f"agent:{agent_name}",
            action="agent_policy_blocked",
            resource_type="ai_observation",
            resource_id=patient_ref_id,
            detail=(
                f"Blocked unsafe output from {raw_result.provider}/{raw_result.model_name} "
                f"(prompt={prompt_version}, violations={exc.violations}, "
                f"phi_redactions={redaction_count})."
            ),
        )
        raise

    write_audit_log(
        clinical_db,
        actor_user_id=actor_user_id,
        actor_role=f"agent:{agent_name}",
        action="agent_llm_call",
        resource_type="ai_observation",
        resource_id=patient_ref_id,
        detail=(
            f"Completed guarded call via {raw_result.provider}/{raw_result.model_name} "
            f"(prompt={prompt_version}, phi_redactions={redaction_count})."
        ),
    )
    return LLMResult(
        text=safe_text,
        provider=raw_result.provider,
        model_name=raw_result.model_name,
        redactions_applied=redaction_count,
    )
