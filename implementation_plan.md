# Parkinson's Care & Monitoring — Architecture & Development Plan (100% Python & Free Stack)

> [!IMPORTANT]
> **Clinical & Regulatory Boundary:** This application is designed strictly for **longitudinal monitoring, structured assessment organisation, and care coordination**. It does **not** diagnose Parkinson's disease, prescribe or modify medications, invent clinical thresholds/risk scores, or replace professional medical judgement. All stage-to-assessment rules must be reviewed and approved by qualified clinicians before clinical use, and all AI-generated summaries or observations are strictly segregated from clinician-confirmed findings.

---

## 1. Proposed System Architecture & 100% Free Python Stack

Built entirely in **Python** with **zero Node.js/JavaScript frameworks**, **zero PostgreSQL administration**, **zero Docker requirement**, and **100% free & open-source tools**:

```mermaid
flowchart TD
    subgraph Clients["Consumer Devices (Any Browser — Phone, Tablet, Desktop)"]
        DocUI["Doctor Portal (Server-Rendered HTML)"]
        PatUI["Patient App (Mobile-First Accessible HTML + Voice Guide)"]
        CareUI["Caregiver Portal (Mobile / Desktop HTML)"]
    end

    subgraph App["Unified Python Application (FastAPI + Jinja2 + HTMX)"]
        Auth["Session / Cookie Auth + Argon2id + TOTP MFA"]
        Policy["RBAC + Relationship & Consent Policy Guard"]
        ClinicalSvc["Clinical & Staging Module"]
        RuleEngine["Deterministic Stage-to-Assessment Rule Engine"]
        AssessSvc["Assessment & Python Signal Processing Module"]
        TrendSvc["Baseline & Longitudinal Trend Module"]
        CommSvc["Messaging & APScheduler Reminder Module"]
        AgentOrch["Bounded Agent Orchestrator"]
    end

    subgraph Data["Free Local Privacy-by-Design Storage (Zero External DB Servers)"]
        SQLite_PII["SQLite DB 1 - Isolated Patient PII (data/patient_pii.db)"]
        SQLite_Clin["SQLite DB 2 - Pseudonymized Clinical & Trends (data/clinical.db)"]
        MediaDir["Local Ephemeral Media Folder (Auto TTL Purge)"]
        Audit["Append-Only Audit Table"]
    end

    subgraph AI["100% Free Pluggable AI / LLM Layer"]
        Redactor["PHI Pseudonymizer / Redactor"]
        LLM["Local Ollama (Free, Offline, Private) or Mock / Free-Tier Cloud Adapter"]
    end

    DocUI --> Auth
    PatUI --> Auth
    CareUI --> Auth
    Auth --> Policy
    Policy --> ClinicalSvc
    Policy --> AssessSvc
    Policy --> TrendSvc
    Policy --> CommSvc
    Policy --> AgentOrch

    ClinicalSvc --> RuleEngine
    AgentOrch --> Policy
    AgentOrch --> RuleEngine
    AgentOrch --> TrendSvc
    AgentOrch --> CommSvc
    AgentOrch --> Redactor
    Redactor --> LLM

    ClinicalSvc --> SQLite_Clin
    ClinicalSvc --> SQLite_PII
    AssessSvc --> SQLite_Clin
    AssessSvc --> MediaDir
    TrendSvc --> SQLite_Clin
    CommSvc --> SQLite_Clin
    Policy --> Audit
    AgentOrch --> Audit
```

### 100% Free Python Technology Stack

| Layer | Free Python Choice | Why It Fits |
| :--- | :--- | :--- |
| **Web UI (All Roles)** | **FastAPI + Jinja2 Templates + HTMX + Accessible CSS** | **Zero Node.js, zero npm, zero JS build step.** Pages are rendered directly from Python with HTMX for smooth partial updates and motor-accessible large-target styling. Works on any phone, tablet, or desktop browser. |
| **Backend & API** | **Python 3.11+ + FastAPI + Pydantic v2** | One clean Python codebase unifying web pages, REST API, signal processing (`numpy`, `scipy`, `librosa`), charts, and AI agents. |
| **Database** | **SQLite (built into Python) + SQLAlchemy 2.0 ORM** | **100% free, zero installation, zero SQL server to manage.** Pure Python ORM models. Physical **PII separation** achieved using two separate SQLite files (`patient_pii.db` and `clinical.db`). Can later switch to another SQL engine via SQLAlchemy without rewriting app logic. |
| **Charts & Visualisation** | **Server-generated SVG / Python Plotly (free open-source)** | Longitudinal doctor trend charts and patient progress summaries generated cleanly from Python without building a JS SPA. |
| **Reminders & Background Jobs** | **APScheduler (pure Python, SQLite job store)** | Runs medication reminders, scheduled assessments, and automatic raw-media TTL cleanup in pure Python—no Redis or Celery required. |
| **Media Storage** | **Local filesystem (`data/ephemeral_media/`) with TTL purge** | Free local storage with automatic deletion after feature extraction (raw audio is never kept by default). |
| **Auth & Security** | **Argon2id (`argon2-cffi`) + signed HTTP-only sessions + `pyotp` (TOTP MFA)** | Free, open-source Python security libraries; zero paid auth vendor lock-in. |
| **AI / Agent Layer** | **Typed Python State Machine + Pluggable Free LLM Adapter** | Uses **Ollama** locally (`llama3.2` / `qwen2.5` / `gemma2` — 100% free, runs offline on your Mac so no patient data ever leaves the machine!), plus a `mock` adapter for fast deterministic tests and optional free-tier cloud adapters (e.g., Gemini API free tier) with strict PHI redaction. |

---

## 2. Database Design & Role-Based Permissions (SQLite + SQLAlchemy)

### Privacy-by-Design Physical Separation (Two SQLite Databases)

1. **`data/patient_pii.db` (Restricted PII Store):** Stores only direct identifiers (`patient_ref_id`, `full_name`, `date_of_birth`, `email`, `phone`, `emergency_contact`). Accessed strictly by authorized human-facing API/UI endpoints.
2. **`data/clinical.db` (Pseudonymized Clinical & Monitoring Store):** References patients exclusively via opaque UUID `patient_ref_id`. Contains all disease stages, assessment protocols, measurements, personal baselines, medication schedules, messages, AI observations, clinical notes, consent grants, and append-only audit logs. ML pipelines and LLM agents **never** open or query `patient_pii.db`.

```mermaid
erDiagram
    USERS ||--o{ CARE_TEAM_LINKS : "participates in"
    PATIENT_PROFILES ||--o{ CARE_TEAM_LINKS : "assigned doctors/caregivers"
    PATIENT_PROFILES ||--o{ CONSENT_GRANTS : "authorizes scopes"
    PATIENT_PROFILES ||--o{ DISEASE_STAGE_RECORDS : "append-only history"
    PATIENT_PROFILES ||--o{ ASSESSMENT_ASSIGNMENTS : "scheduled"
    PATIENT_PROFILES ||--o{ PATIENT_BASELINES : "personal baselines"
    PATIENT_PROFILES ||--o{ AI_OBSERVATIONS : "AI draft insights"
    PATIENT_PROFILES ||--o{ CLINICAL_NOTES : "doctor findings"
    PATIENT_PROFILES ||--o{ MEDICATION_SCHEDULES : "reminder schedules"

    ASSESSMENT_PROTOCOLS ||--o{ STAGE_PROTOCOL_RULES : "maps stages"
    STAGE_PROTOCOL_RULES ||--o{ ASSESSMENT_ASSIGNMENTS : "generates"
    ASSESSMENT_ASSIGNMENTS ||--o{ ASSESSMENT_SESSIONS : "completed as"
    ASSESSMENT_SESSIONS ||--o{ DERIVED_MEASUREMENTS : "produces"
    MEDICATION_SCHEDULES ||--o{ MEDICATION_LOGS : "tracked via"
    USERS ||--o{ AUDIT_LOGS : "logged actions"
```

### Role-Based & Consent-Scoped Permission Matrix

Every route and agent tool passes through a centralized Python **Policy Decision Point (PDP)** enforcing role, care-team assignment, and active revocable patient consent:

| Capability / Resource | Doctor (Assigned) | Patient (Self) | Caregiver (Consented) | AI Agents (Scoped Token) |
| :--- | :--- | :--- | :--- | :--- |
| **Create/Manage Patient Accounts** | Full (assigned patients) | Edit own preferences | None | Prohibited |
| **Record / Update Disease Stage** | Create (append-only) | Read (if doctor permits) | Read (if consented) | Read-only (pseudonymized) |
| **Configure Clinician Stage Rules** | Create / Review / Approve | None | None | Read-only (approved rules only) |
| **Perform Assessments** | View results | Execute & submit | Assist patient (logged flag) | Guide UX; extract derived metrics |
| **Raw Media (e.g., Audio)** | View only if consented | Opt-in / delete anytime | None | Extract features & purge by default |
| **Longitudinal Trends & Baselines** | Full read & annotate | Permitted summary view | Permitted summary view | Compute descriptive deltas only |
| **AI Observations / Draft Reports** | Review, acknowledge, dismiss | Never shown unreviewed clinical drafts | Never shown unreviewed clinical drafts | Create drafts (`source_type='ai_generated'`) |
| **Clinical Notes & Care Plans** | Create & sign | Read shared instructions | Read permitted instructions | Read-only (cannot author/modify) |
| **Medication Reminders** | Create/edit schedule | View & log taken/skipped | Receive alerts & log (if consented) | Send reminders; **cannot prescribe/alter** |

---

## 3. Agent Orchestration Architecture

We separate **deterministic safety-critical Python services** from **bounded LLM agents** (running free via Ollama or `mock` in tests):

- **Patient Profile Guard (Deterministic Python — no LLM):** Enforces RBAC, care-team links, and consent scopes. Cannot be prompt-injected.
- **Assessment Planning Engine (Deterministic Python — no LLM):** Evaluates clinician-approved `stage_protocol_rules` to create assignments. Zero hallucination risk.
- **Assessment Guidance Agent (Bounded LLM + Structured UI):** Provides accessible, step-by-step patient instructions and non-clinical capture-quality coaching.
- **Monitoring Pipeline & Agent (Deterministic Math + Bounded LLM Formatter):** Computes personal baselines and descriptive shifts relative to the patient's own baseline (never invented clinical cutoffs or risk scores).
- **Reporting Agent (Bounded LLM Summarizer):** Produces citation-backed (`derived_measurement_id`) draft progress summaries in `ai_observations` strictly for doctor review.
- **Care Coordination Agent (APScheduler + Bounded Drafting):** Triggers reminders, formats doctor-approved instructions for caregivers, and organizes caregiver observations for the doctor inbox.

---

## 4. AI / ML Research Plan (100% Free Public Datasets & Offline Testing)

Before selecting or training any predictive models, all research is documented in `research/ai-ml-research-dossier.md`:
- **Free Public Datasets:** **UCI Parkinson's Telemonitoring** (CC BY 4.0), **PADS** (PhysioNet CC BY 4.0), **mPower** (Synapse free DUA registration), **PaHaW** (academic license), and **NeuroVoz / PC-GITA**.
- **Strict Validation:** Mandatory subject-wise splitting (`GroupKFold` by `subject_id`), test-retest reliability (ICC), within-patient longitudinal sensitivity, and subgroup error analysis.
- **Technical Testing Without PD Patients:** Synthetic Python signal generators (tap streams, acoustic waveforms), de-identified public dataset replays, and healthy volunteer accessibility testing—always explicitly labeled **"Technical Verification Only — Not Clinically Validated"**.

---

## 5. Incremental Development Roadmap (Milestones)

- **Milestone 0 (Current):** Unified 100% Python + SQLite + Free Stack scaffold, ADRs, AI/ML Research Dossier, Clinician Rule Review Template, and verified pytest/ruff setup.
- **Milestone 1:** Dual-SQLite schema (PII separation), Auth + TOTP MFA, RBAC + Consent Policy Guard, immutable Audit Log, and Doctor / Caregiver / Patient HTML portals.
- **Milestone 2:** Clinician-reviewed Stage Rule Registry + Module 1 (**Accessible Finger-Tapping + Daily Medication/Symptom Check-In**) with deterministic Python feature extraction.
- **Milestone 3:** Per-patient personal baselines, Doctor longitudinal trend charts (Python SVG/Plotly), permitted Patient/Caregiver progress views, and Module 2 (**Sustained Voice Phonation** with automatic raw-audio TTL purge).
- **Milestone 4:** Bounded Agent Orchestrator with free local **Ollama** + `mock` adapter, PHI redactor, Assessment Guidance Agent, citation-backed Reporting Agent, and guardrail red-team tests.
- **Milestone 5:** Medication reminder schedules (`APScheduler`), adherence tracking, Doctor-Patient-Caregiver secure messaging, in-app/email notifications, and Care Coordination Agent.
- **Milestone 6:** Offline public-dataset ML benchmark harness (strict subject-wise CV) and descriptive personal-baseline Monitoring Agent with clinician-configurable sensitivity.

---

## 6. Project Workspace

- **Directory:** `/Users/sarthak_sharma/Documents/developer/parkinsons-care-monitor` (recommended to set as your active workspace).
