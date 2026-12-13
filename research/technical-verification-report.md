# Technical Verification & Limitations Report

> **CRITICAL DISTINCTION — TECHNICAL VERIFICATION ONLY**
> This report summarizes **software engineering, privacy, security, and offline algorithm
> verification** completed across Milestones 0–6 using synthetic fixtures and offline benchmarks.
> **It does NOT constitute clinical validation, medical efficacy proof, or regulatory clearance.**

---

## 1. What Has Been Technically Verified

| Domain | Verification Method | Evidence |
| :--- | :--- | :--- |
| **Privacy-by-Design PII Isolation** | Automated SQLite file inspection (`sqlite3` binary & table check) | `tests/test_auth_and_db.py`, `tests/test_rbac_portals.py` prove direct identifiers live strictly in `data/patient_pii.db` and never appear in `data/clinical.db`. |
| **Authentication & Session Revocation** | Automated HTTP session & replay tests | `tests/test_auth_and_db.py` verifies `hashlib.scrypt` per-user salted hashes, HTTP-only cookies, audit logging, and immediate server-side revocation on logout. |
| **RBAC, Doctor Isolation & Instant Consent Revocation** | Automated cross-role & consent toggle tests | `tests/test_rbac_portals.py`, `tests/test_medications.py`, `tests/test_messaging_and_coordination.py` prove unassigned doctors get `403`, caregivers cannot modify medication schedules, and revoking any patient consent immediately hides stage, progress, assessments, reminders, messages, and prior unread message notifications. |
| **Clinician Rule Governance** | Automated protocol workflow tests | `tests/test_stage_planner.py` proves unapproved draft protocols cannot schedule patient assessments until explicitly approved by a doctor. |
| **Consumer Assessment Signal Processing** | Deterministic synthetic tap streams & synthetic 16-bit PCM WAV fixtures | `tests/test_assessments.py`, `tests/test_voice_assessment.py` verify timing/fatigue math (`tapping_v1.0`), acoustic F0/jitter/shimmer math (`voice_v1.0`), quality gates, and default immediate deletion of raw voice audio. |
| **Personal Baselines & Descriptive Shift Checks** | Multi-session longitudinal fixture tests | `tests/test_monitoring_trends.py`, `tests/test_monitoring_agent.py` verify low-quality session exclusion, personal baseline math, device-change confounder flags, and doctor-only shift notifications. |
| **Bounded AI Guardrails & PHI Redaction** | Red-team hallucinating provider & PHI stripping tests | `tests/test_agent_foundation.py`, `tests/test_bounded_agents.py` prove emails/phones/names are stripped before LLM calls, diagnostic/prescriptive/risk-score outputs are blocked and audited, and AI drafts never write to `clinical_notes` or appear to patients. |
| **Offline Subject-Disjoint ML Harness** | Automated `GroupKFold` zero-leakage assertions | `research/eval_harness.py` & `tests/test_ml_eval_harness.py` verify strict zero subject overlap across train/test splits, train-only feature standardization, within-subject Spearman tracking, and subgroup error reporting. |

---

## 2. Explicit Limitations & Prerequisites Before Real-World Clinical Use

This application must **not** be deployed for real patient care without completing all of the following:

1. **Clinician Review & Sign-Off:** Every stage-to-assessment protocol (`docs/clinician-review/stage-assessment-rules-template.md`) must be reviewed, customized, and signed off by qualified movement-disorder neurologists.
2. **External Public-Dataset & Prospective Clinical Validation:** Offline evaluation on licensed public datasets (mPower, PADS, UCI Telemonitoring) is only a preliminary research step; real-world clinical utility requires prospective IRB-approved validation with people with Parkinson's disease across diverse ages, stages, languages, and consumer devices.
3. **Regulatory Assessment:** Before clinical deployment, obtain legal/regulatory review (e.g., FDA SaMD, EU MDR, or local medical-device frameworks) confirming the product remains within non-diagnostic care-coordination boundaries.
4. **Production Security & Compliance Hardening:** Local SQLite + HTTP localhost is designed for free local development and technical prototyping. Production clinical deployment requires TLS/HTTPS, full-disk/column encryption with KMS, hardened managed backups, MFA (TOTP/WebAuthn), and compliance with applicable health privacy laws (HIPAA, GDPR Art. 9, India DPDP/ABDM).
