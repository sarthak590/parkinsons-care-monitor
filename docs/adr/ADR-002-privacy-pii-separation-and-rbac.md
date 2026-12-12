# ADR-002: Privacy-by-Design, Dual-SQLite PII Separation, and RBAC / Consent

- **Status:** Accepted (Updated for Dual-SQLite Architecture)
- **Date:** 2026-12-11
- **Context:** Patient health records, disease staging, medication schedules, and biometric signals (such as voice recordings) are sensitive health data. Caregivers need selective visibility authorized by the patient and doctor, while AI agents must never access direct PII or bypass consent.

## Decision

1. **Physical PII / Clinical Isolation (Two SQLite Files):**
   - `data/patient_pii.db` stores only direct identifiers (`patient_ref_id`, `full_name`, `date_of_birth`, `email`, `phone`).
   - `data/clinical.db` stores all clinical records, assessment metrics, longitudinal trends, medication reminders, messages, AI observations, clinical notes, and audit logs keyed strictly by opaque UUID `patient_ref_id`.
   - Signal-processing modules, ML harnesses, and AI agent tools are granted database sessions **only** to `data/clinical.db` and never receive access to `data/patient_pii.db`.

2. **Centralized Python Policy Decision Point (PDP):**
   - Every web route, API endpoint, and agent tool invocation passes through a deterministic Python PDP checking:
     1. **Authenticated Role:** `doctor`, `patient`, `caregiver`, `admin`, or `agent_service`.
     2. **Care-Team Relationship:** Active assignment in `care_team_links` for the target `patient_ref_id`.
     3. **Active Consent Scope:** Unexpired, unrevoked record in `consent_grants` (e.g., `view_progress`, `assist_assessments`, `view_med_reminders`, `message_doctor`, `retain_raw_audio`).
   - Automated authorization unit tests verify strict patient isolation and instant consent revocation on every build.

3. **Data Minimization & Raw Biometric TTL:**
   - Raw audio/sensor uploads are stored only transiently in `data/ephemeral_media/` during feature extraction and purged immediately by default unless explicit `retain_raw_audio` consent is active (with bounded TTL cleanup via `APScheduler`).

4. **Immutable Clinical & Audit Trails:**
   - `disease_stage_records`, `clinical_notes`, `consent_grants`, and `audit_logs` are append-only.
   - `ai_observations` and `clinical_notes` live in distinct tables so AI drafts are never confused with clinician-confirmed findings.

## Consequences

- **Positive:** Strong privacy isolation with zero database server complexity; prevents accidental PII leakage into LLM prompts or logs; gives patients transparent, revocable control over caregiver access.
- **Trade-offs:** Without PostgreSQL RLS, enforcement relies on the centralized Python PDP and repository query scoping—mitigated by mandatory repository-layer `patient_ref_id` scoping and comprehensive RBAC automated tests.
