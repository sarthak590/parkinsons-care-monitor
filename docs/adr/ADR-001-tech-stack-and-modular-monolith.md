# ADR-001: 100% Python, SQLite, and Free-Resource Architecture

- **Status:** Accepted (Revised to remove Node.js, PostgreSQL, Redis, and Docker dependencies)
- **Date:** 2026-12-11
- **Context:** The project must be maintainable by a Python-first developer without requiring Node.js/JavaScript frameworks, PostgreSQL database administration, or paid cloud services, while still running on consumer devices (smartphones, tablets, desktops) and enforcing privacy-by-design.

## Decision

1. **Unified Python Web & API Tier — FastAPI + Jinja2 + HTMX + Accessible CSS:**
   - All human role portals (Doctor, Caregiver, Patient) and REST API endpoints are served directly from one Python application (`src/pcm_app`).
   - Server-rendered Jinja2 HTML with lightweight HTMX attributes provides responsive interactivity with **zero Node.js, zero npm, and zero frontend build tooling**.
   - High-contrast, large-touch-target CSS supports motor accessibility on phones, tablets, and desktops.

2. **Database Tier — Built-in SQLite + SQLAlchemy 2.0 ORM (Dual-Database PII Separation):**
   - SQLite is built directly into Python, costs \$0, and requires zero server setup or Docker containers.
   - All queries use pure Python **SQLAlchemy 2.0** models so no manual PostgreSQL administration is needed, while retaining clean portability if a future clinic ever deploys onto another SQL backend.
   - Physical privacy separation is implemented using two isolated SQLite files: `data/patient_pii.db` and `data/clinical.db`.

3. **Background Jobs & Local Ephemeral Storage — APScheduler + Local Filesystem:**
   - Pure-Python `APScheduler` handles medication reminders, scheduled assessments, and automatic raw-media TTL deletion without requiring Redis or Celery.
   - Optional raw media (e.g., voice audio during feature extraction) uses a local ephemeral folder (`data/ephemeral_media/`) with automatic purge—zero cloud bucket cost.

4. **Free AI / LLM Layer — Local Ollama + Mock Adapter (+ Optional Free Cloud Tiers):**
   - **Ollama** runs open-weights models (`llama3.2`, `qwen2.5`, `gemma2`) locally for \$0 with zero external data transfer—ideal for health-data privacy.
   - A `mock` provider supports instant offline CI tests, and the provider adapter allows plugging in free-tier cloud APIs later (with mandatory PHI redaction).

## Consequences

- **Positive:** Single language (Python) across UI, backend, database ORM, signal processing, and AI agents; \$0 running cost; works immediately with `python3 -m venv` and `pip install` without Docker, Node.js, or Postgres.
- **Trade-offs:** Single-node SQLite suits local development, research prototypes, and small single-clinic pilots; multi-clinic horizontal scaling later would switch the SQLAlchemy database URL to a managed SQL server.
