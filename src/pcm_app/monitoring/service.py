"""Per-patient personal baseline computation, longitudinal trends, and clinical notes.

Clinical Safety Principles:
- Baselines are computed strictly from EACH PATIENT'S OWN early valid sessions
  (never population thresholds or invented clinical risk scores).
- Low-quality sessions (e.g., `low_tap_count`) are excluded from baseline math.
- Delta descriptions are purely mathematical/descriptive for clinician review.
- Doctor-authored ClinicalNotes live in `clinical_notes` (separate from AI drafts).
"""

from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from pcm_app.core.models import (
    AssessmentSession,
    ClinicalNote,
    DerivedMeasurement,
    PatientBaseline,
    User,
    utc_now,
)
from pcm_app.core.permissions import require_doctor_for_patient
from pcm_app.core.security import write_audit_log
from pcm_app.monitoring.charts import TrendPoint, render_trend_svg

MIN_BASELINE_SESSIONS = 2
BASELINE_WINDOW_SIZE = 5

TRACKED_CHART_METRICS: list[tuple[str, str]] = [
    ("tap_count", "Finger-Tapping Count (20s)"),
    ("iti_median_ms", "Median Inter-Tap Interval"),
    ("f0_mean_hz", "Voice Fundamental Frequency (F0)"),
    ("jitter_local_pct", "Voice Pitch Perturbation (Jitter)"),
    ("fatigue_score", "Daily Fatigue Rating (1–5)"),
]


@dataclass
class MetricTrendView:
    metric_name: str
    title: str
    unit: str
    point_count: int
    latest_value: float | None
    baseline_median: float | None
    baseline_sample_count: int
    descriptive_delta: str
    device_changed: bool
    svg_markup: str


def _compute_iqr(values: list[float]) -> float:
    """Compute a simple interquartile range (Q3 - Q1) using pure Python."""
    if len(values) < 2:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    lower = ordered[:mid]
    upper = ordered[mid:] if len(ordered) % 2 == 0 else ordered[mid + 1 :]
    if not lower or not upper:
        return 0.0
    return round(float(median(upper) - median(lower)), 4)


def recompute_patient_baselines(
    clinical_db: Session,
    patient_ref_id: str,
    *,
    min_sessions: int = MIN_BASELINE_SESSIONS,
    baseline_window: int = BASELINE_WINDOW_SIZE,
) -> list[PatientBaseline]:
    """Compute or refresh per-patient personal baselines from early valid sessions."""
    valid_measurements = list(
        clinical_db.scalars(
            select(DerivedMeasurement)
            .where(
                DerivedMeasurement.patient_ref_id == patient_ref_id,
                DerivedMeasurement.quality_flag == "valid",
            )
            .order_by(asc(DerivedMeasurement.recorded_at), asc(DerivedMeasurement.id))
        )
    )

    grouped: dict[tuple[str, str], list[DerivedMeasurement]] = defaultdict(list)
    for row in valid_measurements:
        grouped[(row.module_id, row.metric_name)].append(row)

    updated: list[PatientBaseline] = []
    now = utc_now()

    for (module_id, metric_name), rows in grouped.items():
        if len(rows) < min_sessions:
            continue
        window = rows[:baseline_window]
        vals = [r.metric_value for r in window]
        med_val = round(float(median(vals)), 4)
        iqr_val = _compute_iqr(vals)
        unit = window[0].unit

        existing = clinical_db.scalar(
            select(PatientBaseline).where(
                PatientBaseline.patient_ref_id == patient_ref_id,
                PatientBaseline.module_id == module_id,
                PatientBaseline.metric_name == metric_name,
            )
        )
        if existing is None:
            baseline = PatientBaseline(
                patient_ref_id=patient_ref_id,
                module_id=module_id,
                metric_name=metric_name,
                unit=unit,
                baseline_median=med_val,
                baseline_iqr=iqr_val,
                sample_count=len(window),
                computed_at=now,
            )
            clinical_db.add(baseline)
            updated.append(baseline)
        else:
            existing.baseline_median = med_val
            existing.baseline_iqr = iqr_val
            existing.sample_count = len(window)
            existing.computed_at = now
            updated.append(existing)

    clinical_db.commit()
    return updated


def build_patient_trend_views(
    clinical_db: Session,
    patient_ref_id: str,
    *,
    metrics: list[tuple[str, str]] | None = None,
) -> list[MetricTrendView]:
    """Build longitudinal SVG charts and descriptive baseline comparisons for a patient."""
    target_metrics = metrics or TRACKED_CHART_METRICS

    baselines_by_metric: dict[str, PatientBaseline] = {
        b.metric_name: b
        for b in clinical_db.scalars(
            select(PatientBaseline).where(PatientBaseline.patient_ref_id == patient_ref_id)
        )
    }

    sessions_by_id: dict[str, AssessmentSession] = {
        s.id: s
        for s in clinical_db.scalars(
            select(AssessmentSession).where(AssessmentSession.patient_ref_id == patient_ref_id)
        )
    }

    views: list[MetricTrendView] = []
    for metric_name, title in target_metrics:
        rows = list(
            clinical_db.scalars(
                select(DerivedMeasurement)
                .where(
                    DerivedMeasurement.patient_ref_id == patient_ref_id,
                    DerivedMeasurement.metric_name == metric_name,
                    DerivedMeasurement.quality_flag == "valid",
                )
                .order_by(asc(DerivedMeasurement.recorded_at), asc(DerivedMeasurement.id))
            )
        )

        points: list[TrendPoint] = []
        distinct_devices: set[str] = set()
        for row in rows:
            sess = sessions_by_id.get(row.session_id)
            med_state = sess.medication_state if sess else "unsure"
            assisted = bool(sess and sess.assisted_by_caregiver_id)
            device = (sess.device_metadata if sess else "").strip()
            if device:
                distinct_devices.add(device)
            points.append(
                TrendPoint(
                    recorded_at=row.recorded_at,
                    value=row.metric_value,
                    unit=row.unit,
                    medication_state=med_state,
                    quality_flag=row.quality_flag,
                    assisted=assisted,
                    device_metadata=device,
                )
            )

        unit = points[0].unit if points else ""
        baseline = baselines_by_metric.get(metric_name)
        baseline_med = baseline.baseline_median if baseline else None
        baseline_n = baseline.sample_count if baseline else 0
        latest_val = points[-1].value if points else None

        if latest_val is None:
            delta_text = "No valid sessions yet"
        elif baseline_med is None:
            delta_text = (
                f"Need {MIN_BASELINE_SESSIONS} valid sessions to establish personal baseline"
            )
        elif baseline_med == 0:
            diff = latest_val - baseline_med
            delta_text = f"{diff:+.2f} {unit} vs. personal baseline"
        else:
            pct = ((latest_val - baseline_med) / abs(baseline_med)) * 100.0
            delta_text = f"{pct:+.1f}% vs. personal baseline ({baseline_med:.1f} {unit})"

        svg = render_trend_svg(
            title=title,
            unit=unit or "value",
            points=points,
            baseline_median=baseline_med,
        )
        views.append(
            MetricTrendView(
                metric_name=metric_name,
                title=title,
                unit=unit,
                point_count=len(points),
                latest_value=latest_val,
                baseline_median=baseline_med,
                baseline_sample_count=baseline_n,
                descriptive_delta=delta_text,
                device_changed=len(distinct_devices) > 1,
                svg_markup=svg,
            )
        )
    return views


def add_clinical_note(
    clinical_db: Session,
    *,
    doctor: User,
    patient_ref_id: str,
    note_text: str,
    share_with_patient: bool = False,
) -> ClinicalNote:
    """Append a signed doctor-authored clinical note or shared care instruction."""
    require_doctor_for_patient(clinical_db, doctor, patient_ref_id)

    cleaned = note_text.strip()
    if not cleaned:
        raise ValueError("Clinical note text cannot be empty.")

    note = ClinicalNote(
        patient_ref_id=patient_ref_id,
        author_doctor_id=doctor.id,
        source_type="clinician_authored",
        note_text=cleaned,
        share_with_patient=share_with_patient,
    )
    clinical_db.add(note)
    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role=doctor.role,
        action="clinical_note_created",
        resource_type="clinical_note",
        resource_id=patient_ref_id,
        detail=f"Added clinician note (shared_with_patient={share_with_patient}).",
    )
    return note


def list_clinical_notes(
    clinical_db: Session,
    patient_ref_id: str,
    *,
    shared_only: bool = False,
    limit: int = 15,
) -> list[ClinicalNote]:
    stmt = select(ClinicalNote).where(ClinicalNote.patient_ref_id == patient_ref_id)
    if shared_only:
        stmt = stmt.where(ClinicalNote.share_with_patient.is_(True))
    stmt = stmt.order_by(desc(ClinicalNote.created_at), desc(ClinicalNote.id)).limit(limit)
    return list(clinical_db.scalars(stmt))
