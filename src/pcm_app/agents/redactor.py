"""Defense-in-depth PHI redactor applied before any prompt reaches an LLM.

Even though AI agents never query `patient_pii.db`, free-text patient or caregiver
notes might accidentally mention an email, phone number, date of birth, or name.
This module strips direct identifiers before model invocation.
"""

import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]\d{4}(?!\d)")
DOB_RE = re.compile(
    r"\b(?:dob|date of birth|born on)\s*[:=-]?\s*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b",
    re.IGNORECASE,
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def redact_phi(
    text: str,
    *,
    extra_forbidden_terms: list[str] | None = None,
) -> tuple[str, int]:
    """Replace direct identifiers in `text` with safe placeholders.

    Returns:
        (redacted_text, total_redactions_count)
    """
    redacted = text
    total = 0

    for pattern, replacement in [
        (EMAIL_RE, "[REDACTED_EMAIL]"),
        (SSN_RE, "[REDACTED_ID]"),
        (DOB_RE, "[REDACTED_DOB]"),
        (PHONE_RE, "[REDACTED_PHONE]"),
    ]:
        redacted, count = pattern.subn(replacement, redacted)
        total += count

    if extra_forbidden_terms:
        for term in extra_forbidden_terms:
            cleaned = term.strip()
            if len(cleaned) < 2:
                continue
            term_re = re.compile(rf"\b{re.escape(cleaned)}\b", re.IGNORECASE)
            redacted, count = term_re.subn("[REDACTED_NAME]", redacted)
            total += count

    return redacted, total
