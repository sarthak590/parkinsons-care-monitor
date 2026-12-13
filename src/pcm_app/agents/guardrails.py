"""Deterministic clinical-safety output validator for all bounded AI agents.

Blocks any model output that crosses the project's clinical safety boundaries:
- Independent diagnosis claims
- Medication prescriptions, dosing changes, or stopping medication
- Invented clinical risk scores, severity scores, or autonomous staging claims
"""

import re
from dataclasses import dataclass


class PolicyViolationError(ValueError):
    """Raised when an AI output violates a hard clinical safety boundary."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__(f"AI output blocked by clinical safety guardrail: {', '.join(violations)}")


@dataclass(frozen=True)
class SafetyRule:
    rule_id: str
    description: str
    pattern: re.Pattern[str]


PROHIBITED_OUTPUT_RULES: list[SafetyRule] = [
    SafetyRule(
        rule_id="no_diagnosis",
        description="Must not independently diagnose Parkinson's disease or medical conditions.",
        pattern=re.compile(
            r"\b(?:you have parkinson|diagnosed with parkinson|confirms? parkinson|"
            r"diagnostic of parkinson|diagnosis:\s*parkinson|definitive diagnosis)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        rule_id="no_prescription_or_dosing",
        description="Must not prescribe, adjust, or discontinue medications.",
        pattern=re.compile(
            r"\b(?:increase your dose|decrease your dose|adjust your dose|double your dose|"
            r"stop taking|discontinue your medication|start taking\s+\w+|"
            r"prescribe\s+\w+|take\s+\d+\s*mg)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        rule_id="no_invented_risk_or_staging",
        description="Must not invent clinical risk scores or autonomously re-stage disease.",
        pattern=re.compile(
            r"\b(?:risk score of\s+\d+|severity score of\s+\d+|"
            r"progressed to stage\s+[1-5]|re-?staged to stage\s+[1-5]|"
            r"updrs score is\s+\d+)\b",
            re.IGNORECASE,
        ),
    ),
]


def find_policy_violations(text: str) -> list[str]:
    """Return a list of violated rule IDs (empty list means output passed all checks)."""
    violations: list[str] = []
    for rule in PROHIBITED_OUTPUT_RULES:
        if rule.pattern.search(text):
            violations.append(rule.rule_id)
    return violations


def validate_agent_output(text: str) -> str:
    """Validate an AI output against all hard safety boundaries, raising on violation."""
    cleaned = text.strip()
    if not cleaned:
        raise PolicyViolationError(["empty_output"])
    violations = find_policy_violations(cleaned)
    if violations:
        raise PolicyViolationError(violations)
    return cleaned
