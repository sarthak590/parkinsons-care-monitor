"""Pure-Python SVG longitudinal trend chart renderer (zero JS charting dependencies).

Renders accessible inline SVG charts showing:
- Chronological consumer-device measurements
- Dashed horizontal personal baseline line (when established)
- Color-coded dots by self-reported medication state (ON / OFF / Other)
"""

from dataclasses import dataclass
from datetime import datetime
from html import escape

MED_STATE_COLORS: dict[str, str] = {
    "on": "#0f766e",  # teal
    "off": "#d97706",  # amber
    "transitioning": "#6366f1",  # indigo
    "not_taking": "#475569",  # slate
    "unsure": "#64748b",  # muted slate
}


@dataclass(frozen=True)
class TrendPoint:
    recorded_at: datetime
    value: float
    unit: str
    medication_state: str
    quality_flag: str
    assisted: bool
    device_metadata: str


def render_trend_svg(
    *,
    title: str,
    unit: str,
    points: list[TrendPoint],
    baseline_median: float | None = None,
    width: int = 560,
    height: int = 220,
) -> str:
    """Return a clean, self-contained inline SVG string for a longitudinal metric."""
    safe_title = escape(title)
    safe_unit = escape(unit)

    if not points:
        return (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{safe_title} — no data yet" class="trend-svg">'
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#f8fafc" />'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            f'fill="#64748b" font-size="13">No valid sessions recorded yet for {safe_title}.</text>'
            f"</svg>"
        )

    pad_left = 54
    pad_right = 20
    pad_top = 26
    pad_bottom = 44
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    values = [p.value for p in points]
    if baseline_median is not None:
        values.append(baseline_median)

    v_min = min(values)
    v_max = max(values)
    if v_max == v_min:
        margin = abs(v_max) * 0.15 if v_max != 0 else 1.0
        v_min -= margin
        v_max += margin
    else:
        margin = (v_max - v_min) * 0.12
        v_min -= margin
        v_max += margin

    def map_x(idx: int) -> float:
        if len(points) == 1:
            return pad_left + plot_w / 2.0
        return pad_left + (idx / (len(points) - 1)) * plot_w

    def map_y(val: float) -> float:
        ratio = (val - v_min) / (v_max - v_min)
        return pad_top + plot_h - (ratio * plot_h)

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{safe_title} longitudinal trend chart" class="trend-svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" '
        f'fill="#f8fafc" stroke="#e2e8f0" />',
        # Horizontal gridlines (min, mid, max)
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{width - pad_right}" y2="{pad_top}" '
        f'stroke="#e2e8f0" stroke-width="1" />',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h / 2:.1f}" '
        f'x2="{width - pad_right}" y2="{pad_top + plot_h / 2:.1f}" '
        f'stroke="#e2e8f0" stroke-width="1" />',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" '
        f'x2="{width - pad_right}" y2="{pad_top + plot_h}" '
        f'stroke="#cbd5e1" stroke-width="1.5" />',
        # Y-axis labels
        f'<text x="{pad_left - 8}" y="{pad_top + 4}" text-anchor="end" '
        f'fill="#475569" font-size="11">{v_max:.1f}</text>',
        f'<text x="{pad_left - 8}" y="{pad_top + plot_h / 2 + 4:.1f}" text-anchor="end" '
        f'fill="#475569" font-size="11">{(v_min + v_max) / 2:.1f}</text>',
        f'<text x="{pad_left - 8}" y="{pad_top + plot_h + 4}" text-anchor="end" '
        f'fill="#475569" font-size="11">{v_min:.1f}</text>',
        # Chart title
        f'<text x="{pad_left}" y="17" fill="#0f172a" font-size="12" font-weight="700">'
        f"{safe_title} ({safe_unit})</text>",
    ]

    # Personal baseline dashed line
    if baseline_median is not None:
        by = map_y(baseline_median)
        parts.append(
            f'<line x1="{pad_left}" y1="{by:.1f}" x2="{width - pad_right}" y2="{by:.1f}" '
            f'stroke="#0f4c5c" stroke-width="1.5" stroke-dasharray="6 4" />'
        )
        parts.append(
            f'<text x="{width - pad_right - 2}" y="{by - 4:.1f}" text-anchor="end" '
            f'fill="#0f4c5c" font-size="10" font-weight="700">'
            f"Personal Baseline: {baseline_median:.1f}</text>"
        )

    # Trend polyline
    if len(points) >= 2:
        coords = " ".join(f"{map_x(i):.1f},{map_y(p.value):.1f}" for i, p in enumerate(points))
        parts.append(
            f'<polyline fill="none" stroke="#0f4c5c" stroke-width="2" points="{coords}" />'
        )

    # Data point markers color-coded by medication state
    for i, pt in enumerate(points):
        cx = map_x(i)
        cy = map_y(pt.value)
        color = MED_STATE_COLORS.get(pt.medication_state, "#64748b")
        date_str = pt.recorded_at.strftime("%Y-%m-%d %H:%M")
        assisted_label = " | caregiver assisted" if pt.assisted else ""
        tooltip = escape(
            f"{date_str} | {pt.value:.2f} {pt.unit} | med: {pt.medication_state}{assisted_label}"
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{color}" '
            f'stroke="#ffffff" stroke-width="1.5"><title>{tooltip}</title></circle>'
        )

    # X-axis first & last date labels
    first_label = points[0].recorded_at.strftime("%b %d")
    last_label = points[-1].recorded_at.strftime("%b %d")
    parts.append(
        f'<text x="{pad_left}" y="{height - 24}" fill="#64748b" font-size="10">'
        f"{first_label}</text>"
    )
    if len(points) > 1:
        parts.append(
            f'<text x="{width - pad_right}" y="{height - 24}" text-anchor="end" '
            f'fill="#64748b" font-size="10">{last_label}</text>'
        )

    # Medication state legend along bottom
    legend_y = height - 8
    parts.append(
        f'<circle cx="{pad_left + 4}" cy="{legend_y - 3}" r="4" fill="#0f766e" />'
        f'<text x="{pad_left + 12}" y="{legend_y}" fill="#334155" font-size="10">Med ON</text>'
        f'<circle cx="{pad_left + 72}" cy="{legend_y - 3}" r="4" fill="#d97706" />'
        f'<text x="{pad_left + 80}" y="{legend_y}" fill="#334155" font-size="10">Med OFF</text>'
        f'<circle cx="{pad_left + 144}" cy="{legend_y - 3}" r="4" fill="#64748b" />'
        f'<text x="{pad_left + 152}" y="{legend_y}" fill="#334155" font-size="10">'
        f"Other / Unsure</text>"
    )

    parts.append("</svg>")
    return "".join(parts)
