# Parkinson's Care & Monitoring

A **100% Python**, \$0 free-resource, privacy-by-design care coordination and longitudinal monitoring application for people with Parkinson's disease, their caregivers, and their doctors.

> **Clinical & Regulatory Boundary**
> This application is intended strictly for **monitoring, assessment workflow organisation, and care coordination**.
> - It does **not** diagnose Parkinson's disease or replace professional medical judgement.
> - It does **not** prescribe or modify medications, or invent clinical thresholds or risk scores.
> - All stage-to-assessment rules must be reviewed and approved by qualified clinicians before clinical activation.
> - All AI-generated summaries and observations are strictly separated from clinician-confirmed findings.
> - Technical tests, synthetic fixtures, and offline public-dataset benchmarks do **not** constitute clinical validation.

---

## Completed Milestones (0–6)

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **Milestone 0** | 100% Python + SQLite + free-resource scaffold, ADRs, AI/ML Research Dossier & Clinician Review Template | Complete |
| **Milestone 1** | Dual-SQLite PII isolation (`patient_pii.db` vs. `clinical.db`), scrypt auth/sessions, audit log, RBAC + instant patient consent engine, and Doctor / Patient / Caregiver portals | Complete |
| **Milestone 2** | Clinician-approved Stage Protocol registry, deterministic Assessment Planner, and Module 1 (**Daily Check-In + 20s Finger-Tapping**) with pure-Python feature extraction | Complete |
| **Milestone 3** | Per-patient personal baselines, pure-Python SVG longitudinal trend charts, clinician notes, and Module 2 (**Sustained Voice Phonation** with immediate raw-audio deletion by default + TTL purge) | Complete |
| **Milestone 4** | Bounded AI foundation (PHI redactor, safety output guardrails, free local **Ollama `llama3.2`** + offline `mock` adapters), **Assessment Guidance Agent**, and citation-backed **Doctor Reporting Agent** | Complete |
| **Milestone 5** | Human-entered **Medication Reminder Schedules** & adherence logging, consent-scoped **Doctor–Patient–Caregiver Messaging**, in-app **Notifications**, and **Care Coordination Agent** | Complete |
| **Milestone 6** | Deterministic personal-baseline **Monitoring Agent** (doctor-chosen sensitivity, doctor-only alerts) & pure-Python subject-disjoint **Offline ML Evaluation Harness** | Complete |

---

## Quick Start (Pure Python, Zero Node.js, Zero Docker, \$0 Cost)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the web application locally:
```bash
python run.py
```
Open **http://127.0.0.1:8000/login** (synthetic dev demo accounts `dr.sharma`, `patient.alex`, and `caregiver.sam` are listed on the login page in development mode).

### Enable Free Local AI (Optional — Ollama + Llama 3.2)
By default, the app works offline with `LLM_PROVIDER=mock`. To run real private local AI on your computer:
1. Install Ollama from [ollama.com](https://ollama.com) and run `ollama pull llama3.2`.
2. Create `.env` from `.env.example` with `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=llama3.2`.

### Run Automated Tests, Linter & Offline ML Benchmark
```bash
pytest
ruff check src tests research run.py
python research/eval_harness.py --synthetic
```

---

## Key Documentation

- [ADR-001: 100% Python, SQLite & Free-Resource Architecture](docs/adr/ADR-001-tech-stack-and-modular-monolith.md)
- [ADR-002: Privacy-by-Design, Dual-SQLite PII Separation & RBAC/Consent](docs/adr/ADR-002-privacy-pii-separation-and-rbac.md)
- [ADR-003: Hybrid Deterministic Rules & Bounded Agent Architecture](docs/adr/ADR-003-hybrid-deterministic-and-bounded-agents.md)
- [Clinician Review Template: Stage-Based Assessment Rules](docs/clinician-review/stage-assessment-rules-template.md)
- [AI/ML Research Dossier: Free Public Datasets & Validation Strategy](research/ai-ml-research-dossier.md)
- [Technical Verification & Limitations Report](research/technical-verification-report.md)
