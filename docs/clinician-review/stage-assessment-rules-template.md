# Clinician Review Template — Stage-Based Assessment Rules

> **STATUS: DRAFT — NOT CLINICALLY APPROVED**
> Do **not** activate any rule in this template for real patient care until a qualified neurologist or movement-disorder specialist completes and signs off on every section below.
> This application **does not** invent clinical thresholds, severity scores, or treatment rules.

---

## 1. Staging System & Clinical Scope

- **Staging System Used:** `[ ] Hoehn and Yahr (Original 1–5)` / `[ ] Modified Hoehn and Yahr (1, 1.5, 2, 2.5, 3, 4, 5)` / `[ ] Other: ________`
- **Intended Use:** Organising periodic home monitoring assessments on consumer devices (smartphones/tablets) and tracking longitudinal within-patient trends for clinician review.
- **Explicit Exclusions:** Not for diagnosis, emergency triage, medication titration, or automated clinical alerts without doctor oversight.

---

## 2. Stage-to-Assessment Workflow Matrix (To Be Completed by Clinician)

For each stage, specify which consumer-device modules are appropriate, safe, and low-burden for the patient.

| Stage | Recommended Consumer Assessment Modules | Suggested Frequency | Caregiver Assistance Guidance | Safety / Exclusion Notes (e.g., Fall Risk) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** (Unilateral involvement) | `[ ] Finger-Tapping` `[ ] Voice Phonation` `[ ] Daily Check-In` `[ ] Other` | *Clinician to specify (e.g., 2x/week)* | Optional | *Clinician to specify* |
| **Stage 1.5 / 2** (Bilateral without balance impairment) | `[ ] Finger-Tapping` `[ ] Voice Phonation` `[ ] Daily Check-In` `[ ] Other` | *Clinician to specify* | Optional | *Clinician to specify* |
| **Stage 2.5 / 3** (Postural instability; physically independent) | `[ ] Finger-Tapping` `[ ] Voice Phonation` `[ ] Daily Check-In` `[ ] Seated-only tasks` | *Clinician to specify* | Recommended for setup/check-ins | **Do not assign unsupervised standing/walking gait tasks without clinician clearance.** |
| **Stage 4** (Severe disability; still able to walk/stand unassisted) | `[ ] Caregiver-assisted Check-In` `[ ] Seated Voice / Tap (if comfortable)` | *Clinician to specify* | Strongly recommended | Prioritize low-fatigue seated tasks and caregiver observation logs. |
| **Stage 5** (Wheelchair-bound or bedridden unless aided) | `[ ] Caregiver-assisted Daily Check-In` `[ ] Voice (if comfortable)` | *Clinician to specify* | Required | Focus on comfort, medication timing, and caregiver-doctor communication; no standing/mobility tests. |

---

## 3. Contextual Capture Requirements (Clinician Preferences)

- **Medication Timing Tagging:** Should every assessment prompt for self-reported medication state (`ON` / `OFF` / `Transitioning` / `Not taking dopaminergic medication` / `Unsure`)?
  - `[ ] Yes (Recommended)` / `[ ] No`
- **Preferred Capture Window:**
  - `[ ] Consistent time relative to medication dose (specify): ________`
  - `[ ] Flexible patient-chosen window`
- **Maximum Session Duration (to prevent fatigue):** `____ minutes`

---

## 4. Doctor Review & Descriptive Trend Flagging Criteria

> **Note:** The software compares a patient's measurements strictly against **their own personal historical baseline** and surfaces descriptive changes only for the doctor's review inbox. It does **not** label changes as clinical progression or trigger automated patient alarms.

- **Minimum valid sessions before establishing a personal baseline:** `____ sessions` *(Clinician to specify)*
- **Which descriptive changes should be highlighted in the Doctor's pre-visit summary?**
  - `[ ] Sustained decrease in assessment completion / adherence over ____ weeks`
  - `[ ] Multi-session shift from personal baseline in tapping rhythm/speed (clinician-specified sensitivity: ____)`
  - `[ ] Multi-session shift from personal baseline in voice metrics (clinician-specified sensitivity: ____)`
  - `[ ] New or escalated caregiver concern notes`
  - `[ ] Frequent missed medication reminder logs`
- **Urgent Symptom Disclaimer Copy (shown to patients/caregivers):**
  - *"This app is not monitored in real time and is not for emergencies. If you experience a fall, sudden worsening of symptoms, or a medical emergency, contact your doctor or local emergency services immediately."*
  - Clinician edits / approval: `____________________________________`

---

## 5. Clinician Sign-Off Record

| Field | Value |
| :--- | :--- |
| **Protocol Version ID** | `v0.1-draft` |
| **Reviewing Clinician Name & Credentials** | *(Pending)* |
| **Institution / Practice** | *(Pending)* |
| **Review Date** | *(Pending)* |
| **Approval Status** | `DRAFT_PENDING_CLINICAL_REVIEW` |
| **Review Cycle / Expiry Date** | *(Recommend annual review)* |
