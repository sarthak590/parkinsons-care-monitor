# ADR-003: Hybrid Deterministic Rules & Bounded Agent Architecture

- **Status:** Accepted
- **Date:** 2026-12-11
- **Context:** The application uses AI agents to organize workflows, guide patients, monitor longitudinal trends, prepare doctor summaries, and support care coordination. However, unconstrained LLM autonomy poses unacceptable clinical safety risks (hallucinated medical thresholds, unauthorized diagnostic claims, or prompt-injected access-control bypasses).

## Decision

1. **Deterministic Core for Safety-Critical Logic (No LLM in the Decision Path):**
   - **Access & Consent Enforcement (`Patient Profile Guard`):** Pure deterministic Python policy code + dual-SQLite PII isolation. Never delegated to an LLM.
   - **Stage-to-Assessment Scheduling (`Assessment Planning Engine`):** Pure deterministic evaluator over versioned, **clinician-approved** protocol schemas (`clinical_review_status == "clinician_approved"`).
   - **Signal Processing & Baseline Comparison (`Monitoring Pipeline`):** Deterministic DSP/statistical feature extraction comparing current measurements against each patient's **own historical baseline**—never invented population thresholds or risk scores.

2. **Bounded LLM Agents for Communication, Guidance & Summarization:**
   - **Assessment Guidance Agent:** Delivers accessible, step-by-step instructions and non-clinical capture-quality coaching.
   - **Reporting Agent:** Synthesizes verified longitudinal measurements and adherence logs into structured pre-visit summaries for doctor review, with mandatory citations (`derived_measurement_id`) for every quantitative statement.
   - **Care Coordination Agent:** Assists with reminder follow-ups, plain-language reformatting of doctor-approved instructions, and organizing caregiver observations for the doctor inbox.

3. **Zero-Trust Tool Boundaries & Output Guardrails:**
   - Every agent receives a narrow, read/write-scoped capability token tied to `(agent_name, patient_ref_id, active_consents)`.
   - All agent outputs use strict Pydantic schemas and pass a deterministic policy validator blocking diagnostic language, medication/dosing advice, or fabricated clinical scores.
   - Every AI-generated record is persisted in `ai_observations` with `source_type="ai_generated"`, `model_version`, `prompt_version`, and `review_status="pending_review"`.
   - Unreviewed AI observations are **never** surfaced directly to patients or caregivers as clinical findings.

4. **Incremental Rollout:**
   - Introduce deterministic guards and engines in Milestones 1–3; enable Guidance and Reporting agents in Milestone 4; add Care Coordination and descriptive Drift Monitoring agents in Milestones 5–6.

## Consequences

- **Positive:** Eliminates hallucination in clinical scheduling and permissions; ensures full auditability and doctor control; supports offline/local LLMs or HIPAA/GDPR-eligible cloud models behind one adapter.
- **Trade-offs:** Less free-form agent autonomy by design—deliberately trading open-ended flexibility for clinical safety, predictability, and regulatory clarity.
