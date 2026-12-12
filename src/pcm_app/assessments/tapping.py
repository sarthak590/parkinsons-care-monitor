"""Pure-Python deterministic feature extractor for consumer touchscreen finger-tapping.

Technical Monitoring Only:
- Extracts objective timing and rhythm metrics from alternating Left/Right tap timestamps.
- Does NOT diagnose Parkinson's disease or compute clinical risk/severity scores.
- Includes a synthetic tap-stream generator for automated engineering tests without patients.
"""

from dataclasses import dataclass
from statistics import mean, median, stdev
from typing import Literal

TAPPING_PIPELINE_VERSION = "tapping_v1.0"
MIN_VALID_TAPS = 6
DEBOUNCE_SAME_TARGET_MS = 30.0


@dataclass(frozen=True)
class TapEvent:
    timestamp_ms: float
    target: Literal["left", "right"]


@dataclass(frozen=True)
class TappingMetrics:
    tap_count: int
    alternating_ratio: float
    iti_median_ms: float
    iti_mean_ms: float
    iti_cv: float
    fatigue_decrement_pct: float
    quality_flag: str
    pipeline_version: str = TAPPING_PIPELINE_VERSION

    def as_measurement_rows(self) -> list[tuple[str, float, str]]:
        """Return (metric_name, metric_value, unit) tuples for DerivedMeasurement storage."""
        return [
            ("tap_count", float(self.tap_count), "taps"),
            ("alternating_ratio", round(self.alternating_ratio, 4), "ratio"),
            ("iti_median_ms", round(self.iti_median_ms, 2), "ms"),
            ("iti_mean_ms", round(self.iti_mean_ms, 2), "ms"),
            ("iti_cv", round(self.iti_cv, 4), "ratio"),
            ("fatigue_decrement_pct", round(self.fatigue_decrement_pct, 2), "pct"),
        ]


def clean_tap_events(events: list[TapEvent], duration_ms: float = 20000.0) -> list[TapEvent]:
    """Sort taps chronologically, keep events inside the capture window, and debounce."""
    in_window = [
        ev
        for ev in events
        if 0.0 <= ev.timestamp_ms <= duration_ms + 500.0 and ev.target in ("left", "right")
    ]
    in_window.sort(key=lambda ev: ev.timestamp_ms)

    cleaned: list[TapEvent] = []
    for ev in in_window:
        if cleaned:
            prev = cleaned[-1]
            dt = ev.timestamp_ms - prev.timestamp_ms
            # Drop ultra-fast accidental double-bounce on the exact same button
            if ev.target == prev.target and dt < DEBOUNCE_SAME_TARGET_MS:
                continue
        cleaned.append(ev)
    return cleaned


def extract_tapping_features(
    events: list[TapEvent],
    duration_ms: float = 20000.0,
) -> TappingMetrics:
    """Compute interpretable timing, rhythm, and fatigue metrics from tap timestamps."""
    cleaned = clean_tap_events(events, duration_ms=duration_ms)
    tap_count = len(cleaned)

    if tap_count < 2:
        return TappingMetrics(
            tap_count=tap_count,
            alternating_ratio=0.0,
            iti_median_ms=0.0,
            iti_mean_ms=0.0,
            iti_cv=0.0,
            fatigue_decrement_pct=0.0,
            quality_flag="low_tap_count",
        )

    intervals = [
        cleaned[i].timestamp_ms - cleaned[i - 1].timestamp_ms
        for i in range(1, tap_count)
        if cleaned[i].timestamp_ms > cleaned[i - 1].timestamp_ms
    ]
    if not intervals:
        return TappingMetrics(
            tap_count=tap_count,
            alternating_ratio=0.0,
            iti_median_ms=0.0,
            iti_mean_ms=0.0,
            iti_cv=0.0,
            fatigue_decrement_pct=0.0,
            quality_flag="low_tap_count",
        )

    alternations = sum(
        1 for i in range(1, tap_count) if cleaned[i].target != cleaned[i - 1].target
    )
    alternating_ratio = alternations / (tap_count - 1)

    iti_med = float(median(intervals))
    iti_avg = float(mean(intervals))
    iti_sd = float(stdev(intervals)) if len(intervals) >= 2 else 0.0
    iti_cv = (iti_sd / iti_avg) if iti_avg > 0 else 0.0

    # Compare tap counts in the first half vs. second half of the capture window
    midpoint_ms = duration_ms / 2.0
    first_half_taps = sum(1 for ev in cleaned if ev.timestamp_ms < midpoint_ms)
    second_half_taps = sum(1 for ev in cleaned if ev.timestamp_ms >= midpoint_ms)
    if first_half_taps > 0:
        fatigue_decrement_pct = ((second_half_taps - first_half_taps) / first_half_taps) * 100.0
    else:
        fatigue_decrement_pct = 0.0

    quality_flag = "valid" if tap_count >= MIN_VALID_TAPS else "low_tap_count"

    return TappingMetrics(
        tap_count=tap_count,
        alternating_ratio=alternating_ratio,
        iti_median_ms=iti_med,
        iti_mean_ms=iti_avg,
        iti_cv=iti_cv,
        fatigue_decrement_pct=fatigue_decrement_pct,
        quality_flag=quality_flag,
    )


def generate_synthetic_tap_stream(
    *,
    base_interval_ms: float = 250.0,
    duration_ms: float = 20000.0,
    fatigue_slowdown_factor: float = 1.0,
    jitter_pattern_ms: list[float] | None = None,
) -> list[TapEvent]:
    """Deterministic synthetic tap generator for technical verification (not clinical data).

    Args:
        base_interval_ms: Starting gap between taps in milliseconds.
        duration_ms: Total window length in milliseconds.
        fatigue_slowdown_factor: Multiplier applied linearly toward the end of the window
            (e.g., 1.0 = steady speed, 1.5 = 50% slower intervals by the end).
        jitter_pattern_ms: Optional repeating sequence of timing offsets in milliseconds.
    """
    events: list[TapEvent] = []
    t = 0.0
    idx = 0
    jitter = jitter_pattern_ms or [0.0]

    while t <= duration_ms:
        target: Literal["left", "right"] = "left" if idx % 2 == 0 else "right"
        events.append(TapEvent(timestamp_ms=round(t, 2), target=target))
        progress = min(1.0, t / duration_ms) if duration_ms > 0 else 0.0
        interval = base_interval_ms * (1.0 + (fatigue_slowdown_factor - 1.0) * progress)
        interval = max(40.0, interval + jitter[idx % len(jitter)])
        t += interval
        idx += 1

    return events
