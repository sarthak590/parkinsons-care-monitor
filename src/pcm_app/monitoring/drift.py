"""Deterministic personal-baseline shift detector (Zero LLM, Zero Population Cutoffs).

Clinical Safety Principles:
- Compares each patient's recent valid measurements strictly against THEIR OWN
  personal baseline (`PatientBaseline`).
- Sensitivity percentage is explicitly supplied by the reviewing doctor (never a
  hardcoded clinical cutoff or disease-progression threshold).
- Explicitly reports contextual confounders (medication ON/OFF states and device
  changes) alongside exact cited `derived_measurement.id` records.
"""

from dataclasses import dataclass
from statistics import mean

from sqlalchemy import asc, select
from sqlalchemy.orm import Session

from pcm_app.core.models import (
    AssessmentSession,
    DerivedMeasurement,
    PatientBaseline,
)

MONITORED_DRIFT_METRICS = (
    "tap_count",
    "iti_median_ms",
    "f0_mean_hz",
    "jitter_local_pct",
    "fatigue_score",
)


@dataclass(frozen=True)
class ShiftFinding:
    metric_name: str
    module_id: str
    unit: str
    baseline_median: float
    recent_mean: float
    pct_change: float
    recent_sample_count: int
    cited_measurement_ids: list[str]
    med_states_in_recent: list[str]
    device_changed: bool


def detect_personal_baseline_shifts(
    clinical_db: Session,
    patient_ref_id: str,
    *,
    sensitivity_pct: float = 20.0,
    recent_window: int = 2,
) -> tuple[list[ShiftFinding], list[str]]:
    """Detect descriptive shifts exceeding +/-`sensitivity_pct` from personal baseline.

    Returns:
        (findings, all_checked_measurement_ids)
    """
    if not (5.0 <= sensitivity_pct <= 100.0):
        raise ValueError("Sensitivity percentage must be between 5% and 100%.")

    baselines = list(
        clinical_db.scalars(
            select(PatientBaseline).where(PatientBaseline.patient_ref_id == patient_ref_id)
        )
    )
    sessions_by_id = {
        s.id: s
        for s in clinical_db.scalars(
            select(AssessmentSession).where(AssessmentSession.patient_ref_id == patient_ref_id)
        )
    }

    findings: list[ShiftFinding] = []
    all_checked_ids: list[str] = []

    for baseline in baselines:
        if baseline.metric_name not in MONITORED_DRIFT_METRICS:
            continue
        if baseline.baseline_median == 0:
            continue

        valid_rows = list(
            clinical_db.scalars(
                select(DerivedMeasurement)
                .where(
                    DerivedMeasurement.patient_ref_id == patient_ref_id,
                    DerivedMeasurement.metric_name == baseline.metric_name,
                    DerivedMeasurement.quality_flag == "valid",
                )
                .order_by(asc(DerivedMeasurement.recorded_at), asc(DerivedMeasurement.id))
            )
        )
        # Require at least one session beyond the baseline window, or >= 3 valid sessions total
        if len(valid_rows) < max(3, recent_window + 1):
            continue

        recent_rows = valid_rows[-recent_window:]
        recent_ids = [r.id for r in recent_rows]
        all_checked_ids.extend(recent_ids)

        recent_avg = float(mean(r.metric_value for r in recent_rows))
        pct_change = ((recent_avg - baseline.baseline_median) / abs(baseline.baseline_median)) * 100

        if abs(pct_change) < sensitivity_pct:
            continue

        devices = {
            sessions_by_id[r.session_id].device_metadata.strip()
            for r in valid_rows
            if r.session_id in sessions_by_id
            and sessions_by_id[r.session_id].device_metadata.strip()
        }
        recent_med_states = sorted(
            {
                sessions_by_id[r.session_id].medication_state
                for r in recent_rows
                if r.session_id in sessions_by_id
            }
        )

        findings.append(
            ShiftFinding(
                metric_name=baseline.metric_name,
                module_id=baseline.module_id,
                unit=baseline.unit,
                baseline_median=round(baseline.baseline_median, 2),
                recent_mean=round(recent_avg, 2),
                pct_change=round(pct_change, 1),
                recent_sample_count=len(recent_rows),
                cited_measurement_ids=recent_ids,
                med_states_in_recent=recent_med_states,
                device_changed=len(devices) > 1,
            )
        )

    return findings, all_checked_ids
