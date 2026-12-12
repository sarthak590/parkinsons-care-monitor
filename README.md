# Parkinson's Care & Monitoring

A **100% Python**, free-resource, privacy-by-design care coordination and longitudinal monitoring application for people with Parkinson's disease, their caregivers, and their doctors.

> **Clinical & Regulatory Boundary**
> This application is intended strictly for **monitoring, assessment workflow organisation, and care coordination**.
> - It does **not** diagnose Parkinson's disease or replace professional medical judgement.
> - It does **not** prescribe or modify medications, or invent clinical thresholds or risk scores.
> - All stage-to-assessment rules must be reviewed and approved by qualified clinicians before clinical activation.
> - All AI-generated summaries and observations are explicitly separated from clinician-confirmed findings.

---

## Technology Stack (100% Python & Free Resources)

- **Language:** Python 3.11+ (zero Node.js, zero JavaScript build tools)
- **Web UI & API:** FastAPI + Jinja2 HTML templates + accessible CSS (runs in any phone, tablet, or desktop browser)
- **Database:** Built-in **SQLite** + SQLAlchemy 2.0 ORM (zero PostgreSQL/Docker setup; two isolated DB files for PII vs. clinical data)
- **Reminders & Background Jobs:** APScheduler (pure Python, no Redis needed)
- **AI / LLM Layer:** Free local **Ollama** (private, offline, \$0 cost) + `mock` mode for instant tests
- **ML & Signal Processing:** Open-source Python (`numpy`, `scipy`, `scikit-learn`) + free public academic datasets

---

## Repository Structure

```text
parkinsons-care-monitor/
├── src/pcm_app/
│   ├── main.py               # FastAPI web UI + API entrypoint
│   ├── config.py             # Typed configuration (SQLite paths, free LLM settings)
│   ├── templates/            # Server-rendered Jinja2 HTML templates
│   ├── static/               # Accessible high-contrast CSS
│   ├── core/                 # Auth, RBAC/consent Policy Guard, dual-SQLite DB, audit log
│   ├── clinical/             # Doctor staging & clinician-reviewed protocol rules
│   ├── assessments/          # Consumer-device assessments & Python signal processing
│   ├── monitoring/           # Personal baselines & longitudinal trends
│   ├── agents/               # Bounded agents + free Ollama/mock LLM adapter
│   └── coordination/         # Medication reminders (APScheduler) & care messaging
├── packages/schemas/         # Clinician-reviewable JSON protocol schemas
├── docs/
│   ├── adr/                  # Architecture Decision Records
│   └── clinician-review/     # Clinician sign-off templates for stage-based rules
├── research/                 # AI/ML Research Dossier (free public datasets)
├── tests/                    # Pytest test suite
├── pyproject.toml            # Python project & dependencies
└── .env.example              # Local config template (never commit real secrets)
```

---

## Quick Start (3 Commands — Pure Python, No Docker Needed)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite and linter:
```bash
pytest
ruff check .
```

Start the local web application:
```bash
python run.py
```
*(Or `uvicorn --app-dir src pcm_app.main:app --reload --port 8000`)*
Open `http://127.0.0.1:8000` in your browser.

---

## Key Documentation

- [ADR-001: 100% Python, SQLite & Free-Resource Architecture](docs/adr/ADR-001-tech-stack-and-modular-monolith.md)
- [ADR-002: Privacy-by-Design, Dual-SQLite PII Separation & RBAC/Consent](docs/adr/ADR-002-privacy-pii-separation-and-rbac.md)
- [ADR-003: Hybrid Deterministic Rules & Bounded Agent Architecture](docs/adr/ADR-003-hybrid-deterministic-and-bounded-agents.md)
- [Clinician Review Template: Stage-Based Assessment Rules](docs/clinician-review/stage-assessment-rules-template.md)
- [AI/ML Research Dossier: Free Public Datasets & Validation Strategy](research/ai-ml-research-dossier.md)
