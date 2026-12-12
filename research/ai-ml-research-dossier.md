# AI / ML Research Dossier — Consumer-Device Parkinson's Monitoring

> **Scientific & Regulatory Notice**
> This dossier documents public datasets, assessment modalities, candidate model architectures, evaluation protocols, and technical testing strategies **prior to selecting or training any production models**.
> - **No Clinical Validation Claim:** Performance on public datasets, synthetic signals, or healthy volunteer usability tests **does not** constitute clinical validation.
> - **Monitoring Only:** All modeling efforts target **within-patient longitudinal measurement and descriptive trend tracking**, never automated diagnosis, staging replacement, or treatment recommendations.

---

## 1. Consumer-Device Modalities & Scientific Evidence

Because this application must run on **everyday consumer devices** (smartphones, tablets, and optionally standard smartwatches) without specialized clinical hardware, assessment modalities are prioritized by accessibility, capture reliability, and peer-reviewed evidence linking digital metrics to motor/non-motor constructs in MDS-UPDRS and Hoehn & Yahr staging:

| Priority | Modality | Consumer Hardware Required | Core Quantifiable Features | Evidence Summary & Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **1 (Milestone 2)** | **Touchscreen Finger-Tapping** (alternating 2-target tap task, 20–30 s) | Smartphone or tablet touchscreen | Total tap count, inter-tap interval (ITI) mean/median, ITI coefficient of variation (rhythm irregularity), spatial drift, fatigue decrement (first half vs. second half). | Well-established digital correlate of upper-limb bradykinesia and hypokinesia (related to MDS-UPDRS Part III finger-tapping constructs; used extensively in mPower and Roche Floodlight/PD studies). Requires large forgiving touch zones for tremor tolerance. |
| **2 (Milestone 2)** | **Structured Daily Check-In & Medication State Tagging** | Any browser/phone | Self-reported medication state (`ON`/`OFF`/transitioning), fatigue, sleep quality, caregiver notes. | Essential context for interpreting *any* motor sensor metric—without ON/OFF medication timing, motor fluctuation looks like noise or false progression. |
| **3 (Milestone 3)** | **Sustained Voice Phonation** (e.g., `/aa/` for 5–10 s) | Built-in phone/laptop microphone | Fundamental frequency (`F0`) stability, jitter, shimmer, harmonics-to-noise ratio (HNR), cepstral peak prominence (CPP), voice activity / amplitude decay. | Dysarthria and hypophonia affect a majority of people with PD over the course of the disease. Highly sensitive to ambient noise, microphone hardware, and distance to mouth—requires client-side signal-to-noise quality gating and **biometric privacy controls** (extract features, purge raw audio by default). |
| **4 (Future / Optional)** | **Touchscreen Spiral / Wave Drawing** | Tablet/smartphone touchscreen | Drawing velocity, velocity variability, radial deviation from reference spiral, pause frequency. | Captures fine-motor tremor and micrographia-related kinematics. However, standard phone touchscreens lack pen pressure and in-air trajectory signals present in specialized digitizers (like PaHaW). |
| **5 (Future / Clinician-Cleared Only)** | **Walking / Gait & Postural Balance IMU** | Smartphone accelerometer/gyroscope or consumer smartwatch | Cadence, step regularity, turning angular velocity, sway area. | Strong literature for gait variability and arm-swing asymmetry, **but** carries fall risk for patients with postural instability (H&Y Stage >= 2.5/3). Must **never** be assigned without explicit clinician clearance and safe environment guidance. |

---

## 2. Public Datasets Audit (Labels, Licenses, Demographics & Limitations)

| Dataset | Host & Access Type | License / DUA Requirements | Modalities Included | Labels & Ground Truth | Demographic Coverage & Known Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **mPower (Mobile Parkinson Disease Study)** | Synapse (Sage Bionetworks) — **Controlled-open** | Free Synapse account + signed Data Use Agreement (DUA) + data use statement; strict prohibition on re-identification. | Smartphone voice (`/aa/`), finger tapping, walking/balance IMU, spatial memory, surveys. | Predominantly **self-reported** PD diagnosis & medication timing; subsets include MDS-UPDRS and PDQ-8 surveys. | Large longitudinal cohort (thousands of users), **but** strong self-selection bias (iOS-heavy, younger, more tech-literate, English-speaking US cohort), high user attrition after initial weeks, and noisy self-reported labels. |
| **PADS (Parkinson's Disease Smartwatch Dataset)** | PhysioNet (`v1.0.0`) — **Open / Credentialed** | PhysioNet open health data terms (CC BY 4.0 / PhysioNet attribution & DUA). | Dual smartwatch + smartphone IMU during interactive neurological tasks + clinical questionnaires. | Clinician-confirmed PD, healthy controls, AND **differential diagnosis (DD)** controls (e.g., essential tremor, atypical parkinsonism). | High-value clinician-verified ground truth across hundreds of subjects, **but** single-center German cohort and collected with two smartwatches (requires testing degradation to single-device phone/watch setups). |
| **PaHaW (Parkinson's Disease Handwriting Database)** | BDALab (Masaryk University) — **Restricted academic** | Formal signed License Agreement emailed to dataset coordinators. | Digitizing tablet handwriting, Archimedean spiral, and wave drawing (x, y, timestamp, pen pressure, tilt, in-air). | Neurologist-diagnosed PD vs. age/sex-matched healthy controls. | Small sample size (~75 subjects), single language/region (Czech), and relies on specialized Wacom digitizing tablet pressure/in-air channels absent on consumer phone touchscreens. |
| **UCI Parkinson's Voice & Telemonitoring Datasets** | UCI ML Repository — **Open academic** | CC BY 4.0 (attribution required). | Pre-extracted acoustic features from sustained vowel phonations (jitter, shimmer, NHR, RPDE, DFA, PPE). | Clinician-rated total & motor UPDRS (Telemonitoring, ~42 subjects, 6-month longitudinal) or binary PD status (~31 subjects). | Very small subject count with many repeated recordings per person; notoriously prone to **subject data leakage** in naive published papers; recorded on controlled clinical microphones rather than noisy consumer smartphones. |
| **NeuroVoz / PC-GITA** | Academic repositories — **Restricted / Research** | Research license / institutional request. | Castilian / Colombian Spanish speech (sustained vowels, diadochokinetic tasks, reading, monologues). | Clinician-assessed PD status and MDS-UPDRS speech/motor subscores. | Valuable for non-English acoustic benchmarking, **but** language-specific prosody/phonetics limit cross-lingual generalization without careful feature normalization. |

### Dataset Governance Rule for This Repository
- **Never commit raw dataset files** into git (`.gitignore` excludes `research/data/`, `.wav`, `.csv`, `.parquet`).
- Each team member or environment must independently satisfy dataset DUAs (e.g., Synapse / PhysioNet registration) before running Milestone 6 offline evaluation scripts.

---

## 3. Candidate Model Architectures (Task-Specific, Interpretable First)

Because doctors must understand *why* a measurement changed—and because small/noisy cohorts punish over-parameterized black boxes—model selection follows a **progressive complexity ladder**:

1. **Tier 0 (Deterministic Biomechanical & Acoustic Feature Extraction — Milestones 2–3):**
   - **Finger-Tapping:** Inter-tap interval (ITI) median, IQR, CV, tap count, alternating accuracy, temporal slope (fatigue decrement).
   - **Voice Phonation:** `F0` mean/SD, local jitter, local shimmer, HNR, smoothed cepstral peak prominence (CPPS), signal-to-noise ratio (SNR quality gate).
   - **Why first:** Directly interpretable by clinicians, zero training-data bias, completely deterministic, and immediately usable for within-patient longitudinal plots.

2. **Tier 1 (Per-Patient Longitudinal Baseline & Statistical Drift — Milestones 3 & 6):**
   - Robust personal baseline (median & MAD over each patient's initial `N` clinician-specified valid sessions, stratified by medication `ON`/`OFF` tag and device ID).
   - Change-point / trend estimators (e.g., rolling z-score / robust modified z-score, Theil-Sen slope, CUSUM / EWMA) producing **descriptive** trend summaries (e.g., *"Median ITI increased by 14% across the last 4 ON-state sessions relative to personal baseline"*).

3. **Tier 2 (Research-Only Supervised / Representation Models — Milestone 6 Offline Evaluation):**
   - **Tabular Derived Features:** Regularized linear / mixed-effects longitudinal models (`statsmodels`), LightGBM / XGBoost with monotonic constraints and SHAP explainability.
   - **Raw Temporal / Spectral Signals (only if Tier 2 tabular baseline is outperformed cleanly on external validation):** Lightweight 1D-CNN / TCN for tap/IMU sequences; pre-trained acoustic encoders (e.g., Wav2Vec2 / HuBERT frozen embeddings + linear probe) evaluated carefully for microphone/language invariance.
   - **Strict Rule:** Research models stay offline in `/research` until independently validated with clinical partners and regulatory review.

---

## 4. Evaluation Metrics & Validation Strategy

To avoid common methodological pitfalls in digital-health ML papers, every experiment in Milestone 6 must enforce:

1. **Mandatory Subject-Wise Splitting:**
   - Use `GroupKFold` / `StratifiedGroupKFold` grouped strictly by `subject_id` (and temporal split for longitudinal forecasting).
   - Automated unit assertions in the evaluation harness will **fail the run** if any `subject_id` overlaps between train, validation, and test partitions.
2. **Longitudinal & Reliability Metrics (Aligned to Monitoring, Not Diagnosis):**
   - **Test-Retest Reliability:** Intraclass Correlation Coefficient (ICC) on stable repeated sessions.
   - **Longitudinal Sensitivity:** Within-subject correlation / Standardized Response Mean (SRM) on datasets with repeated clinical ratings (e.g., UCI Telemonitoring, mPower longitudinal subset).
   - **Continuous Error & Rank Agreement:** MAE, RMSE, Spearman's rank correlation (for continuous UPDRS-related proxy tasks in offline research).
   - **Calibration & Subgroup Parity:** Report metrics disaggregated by age bracket, sex, device model/OS, and medication state (`ON` vs. `OFF`).
3. **Confounder & Leakage Checks:**
   - Test whether models accidentally predict **device type, microphone noise floor, or recording app version** instead of motor/acoustic physiology (domain-probe check).

---

## 5. Generalisation & External-Validity Limitations

Even strong cross-validation results on public datasets cannot be extrapolated directly to real-world patient care due to:
- **Cohort & Demographic Shift:** Public smartphone datasets under-represent older adults (75+), advanced stages (H&Y 4–5), lower digital literacy populations, and non-Western/non-English-speaking patients.
- **Hardware & Environment Drift:** Consumer microphones, touchscreen polling rates, and OS audio preprocessing (noise suppression, automatic gain control) vary widely across phones and change across OS updates.
- **Medication & Daily Fluctuation Confounding:** Levodopa `ON`/`OFF` cycles, dyskinesia, sleep deprivation, stress, and acute illness can cause larger hour-to-hour swings than months of underlying progression.
- **Differential Diagnosis Ambiguity:** Tremor or slowing in home tasks is not specific to Parkinson's disease (essential tremor, arthritis, neuropathy, fatigue produce overlapping signatures)—reinforcing why this system **must never diagnose**.

---

## 6. Testing Technical Functionality Without Access to People with Parkinson's Disease

During software development (Milestones 1–6), we verify **engineering correctness, accessibility, and privacy** without requiring access to patients with PD using three complementary layers:

1. **Deterministic Synthetic Signal Fixtures (Automated CI):**
   - *Finger-tapping simulator:* Generates controlled tap timestamp streams with known cadence, jitter/variance, and linear fatigue decay to verify exact mathematical output of feature extractors and baseline-drift math.
   - *Acoustic test fixtures:* Synthesized steady and modulated harmonic waveforms (with controlled pitch perturbation, amplitude perturbation, and background white noise) to verify acoustic extractors and SNR rejection gates.
2. **De-Identified Public Dataset Replay (Offline Technical Harness):**
   - Stream licensed, de-identified records (e.g., mPower tapping/voice or PADS IMU) through the exact ingestion API, feature-extraction worker, and doctor trend visualization pipeline to validate scale, edge cases, and missing-data handling.
3. **Healthy Volunteer Usability & Accessibility Testing:**
   - Evaluate motor-accessibility UX (large targets, high contrast, forgiving touch spacing, clear audio/text guidance, caregiver-assisted completion flows) with healthy testers, including simulated slow/irregular tapping inputs.

> **Mandatory Reporting Boundary:** All outputs from synthetic fixtures, public dataset replays, and healthy volunteer sessions must be explicitly labeled **"Technical Verification Only — Not Clinically Validated"** in test reports, UI prototypes, and documentation.
