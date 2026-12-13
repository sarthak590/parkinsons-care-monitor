"""Offline Pure-Python ML Evaluation Harness (Strict Subject-Wise CV, Zero Leakage).

SCIENTIFIC & REGULATORY NOTICE:
- For offline research and technical verification ONLY.
- Performance on public datasets or synthetic cohorts does NOT constitute clinical validation.
- Enforces strict subject-disjoint cross-validation (`GroupKFold`) with runtime assertions
  that FAIL immediately if any `subject_id` overlaps between train and test splits.

Usage:
    # Run synthetic longitudinal technical benchmark (no external data needed):
    python research/eval_harness.py --synthetic

    # Evaluate a locally downloaded UCI Parkinson's Telemonitoring CSV (CC BY 4.0):
    python research/eval_harness.py --uci-csv research/data/parkinsons_updrs.data
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


class SubjectLeakageError(RuntimeError):
    """Raised whenever the same subject_id appears in both train and test sets."""


@dataclass(frozen=True)
class SubjectRecord:
    subject_id: str
    features: dict[str, float]
    target: float
    subgroup: str = "unspecified"


def assert_zero_subject_leakage(
    train_rows: list[SubjectRecord],
    test_rows: list[SubjectRecord],
) -> None:
    """Fail immediately if ANY subject appears in both train and test partitions."""
    train_subjects = {r.subject_id for r in train_rows}
    test_subjects = {r.subject_id for r in test_rows}
    overlap = train_subjects & test_subjects
    if overlap:
        raise SubjectLeakageError(
            f"Data leakage detected! Subjects present in both train and test: {sorted(overlap)}"
        )


def group_kfold_splits(
    records: list[SubjectRecord],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[SubjectRecord], list[SubjectRecord]]]:
    """Split records strictly by `subject_id` into `n_splits` disjoint folds."""
    by_subject: dict[str, list[SubjectRecord]] = defaultdict(list)
    for rec in records:
        by_subject[rec.subject_id].append(rec)

    subject_ids = sorted(by_subject.keys())
    if len(subject_ids) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct subjects for {n_splits}-fold GroupKFold; "
            f"got {len(subject_ids)}."
        )

    rng = random.Random(seed)
    rng.shuffle(subject_ids)

    fold_subjects: list[set[str]] = [set() for _ in range(n_splits)]
    for idx, sid in enumerate(subject_ids):
        fold_subjects[idx % n_splits].add(sid)

    splits: list[tuple[list[SubjectRecord], list[SubjectRecord]]] = []
    for test_sids in fold_subjects:
        train_rows = [r for r in records if r.subject_id not in test_sids]
        test_rows = [r for r in records if r.subject_id in test_sids]
        assert_zero_subject_leakage(train_rows, test_rows)
        splits.append((train_rows, test_rows))
    return splits


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve Ax = b using Gaussian elimination with partial pivoting (pure Python)."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix encountered while solving ridge regression.")
        aug[col], aug[pivot] = aug[pivot], aug[col]

        pivot_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot_val

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


class RidgeLinearRegressor:
    """Interpretable L2-regularized linear model with train-only feature standardization."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.feature_names: list[str] = []
        self.means: list[float] = []
        self.stds: list[float] = []
        self.bias: float = 0.0
        self.weights: list[float] = []

    def fit(self, train_rows: list[SubjectRecord]) -> RidgeLinearRegressor:
        if not train_rows:
            raise ValueError("Cannot fit model on empty training data.")
        self.feature_names = sorted(train_rows[0].features.keys())
        n_samples = len(train_rows)
        n_feat = len(self.feature_names)

        # Compute standardization stats STRICTLY on train fold (prevents scaling leakage!)
        cols = [[row.features[name] for row in train_rows] for name in self.feature_names]
        self.means = [mean(c) for c in cols]
        self.stds = []
        for c, mu in zip(cols, self.means, strict=True):
            var = sum((x - mu) ** 2 for x in c) / max(1, n_samples)
            self.stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

        y = [row.target for row in train_rows]
        self.bias = mean(y)
        y_centered = [val - self.bias for val in y]

        x_std = [
            [
                (row.features[name] - self.means[j]) / self.stds[j]
                for j, name in enumerate(self.feature_names)
            ]
            for row in train_rows
        ]

        # Normal equations: (X^T X + alpha * I) w = X^T y_centered
        xtx = [[0.0 for _ in range(n_feat)] for _ in range(n_feat)]
        xty = [0.0 for _ in range(n_feat)]
        for i in range(n_samples):
            row_x = x_std[i]
            yi = y_centered[i]
            for j in range(n_feat):
                xty[j] += row_x[j] * yi
                for k in range(n_feat):
                    xtx[j][k] += row_x[j] * row_x[k]

        for j in range(n_feat):
            xtx[j][j] += self.alpha

        self.weights = _solve_linear_system(xtx, xty)
        return self

    def predict_one(self, features: dict[str, float]) -> float:
        total = self.bias
        for j, name in enumerate(self.feature_names):
            z = (features[name] - self.means[j]) / self.stds[j]
            total += self.weights[j] * z
        return total


def _rank_values(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(xs: list[float], ys: list[float]) -> float | None:
    """Compute Spearman rank correlation in pure Python."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    rx = _rank_values(xs)
    ry = _rank_values(ys)
    mx = mean(rx)
    my = mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return None
    return num / (den_x * den_y)


def run_subject_wise_benchmark(
    records: list[SubjectRecord],
    *,
    dataset_label: str,
    n_splits: int = 5,
    alpha: float = 1.0,
    seed: int = 42,
) -> dict:
    """Run strict subject-wise GroupKFold CV and compute overall & subgroup metrics."""
    splits = group_kfold_splits(records, n_splits=n_splits, seed=seed)

    all_true: list[float] = []
    all_pred: list[float] = []
    by_subject_preds: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_subgroup_errors: dict[str, list[float]] = defaultdict(list)
    fold_maes: list[float] = []

    for train_rows, test_rows in splits:
        assert_zero_subject_leakage(train_rows, test_rows)
        model = RidgeLinearRegressor(alpha=alpha).fit(train_rows)

        fold_abs_errs: list[float] = []
        for row in test_rows:
            pred = model.predict_one(row.features)
            err = pred - row.target
            all_true.append(row.target)
            all_pred.append(pred)
            by_subject_preds[row.subject_id].append((row.target, pred))
            by_subgroup_errors[row.subgroup].append(err)
            fold_abs_errs.append(abs(err))

        fold_maes.append(mean(fold_abs_errs))

    abs_errors = [abs(p - t) for t, p in zip(all_true, all_pred, strict=True)]
    sq_errors = [(p - t) ** 2 for t, p in zip(all_true, all_pred, strict=True)]
    overall_mae = round(mean(abs_errors), 4)
    overall_rmse = round(math.sqrt(mean(sq_errors)), 4)
    overall_spearman = spearman_correlation(all_true, all_pred)

    within_corrs: list[float] = []
    for pairs in by_subject_preds.values():
        if len(pairs) >= 3:
            rho = spearman_correlation([p[0] for p in pairs], [p[1] for p in pairs])
            if rho is not None:
                within_corrs.append(rho)
    within_subject_rho = round(mean(within_corrs), 4) if within_corrs else None

    subgroup_metrics = {
        sg: {
            "n_records": len(errs),
            "mae": round(mean(abs(e) for e in errs), 4),
            "rmse": round(math.sqrt(mean(e * e for e in errs)), 4),
        }
        for sg, errs in sorted(by_subgroup_errors.items())
    }

    return {
        "disclaimer": (
            "TECHNICAL VERIFICATION / OFFLINE RESEARCH ONLY — NOT CLINICALLY VALIDATED. "
            "Do not use public-dataset or synthetic metrics to claim clinical efficacy."
        ),
        "clinically_validated": False,
        "dataset_label": dataset_label,
        "validation_protocol": (
            f"{n_splits}-fold subject-disjoint GroupKFold (zero subject overlap)"
        ),
        "n_subjects": len(by_subject_preds),
        "n_records": len(records),
        "overall_metrics": {
            "mae": overall_mae,
            "rmse": overall_rmse,
            "spearman_rho": round(overall_spearman, 4) if overall_spearman is not None else None,
            "within_subject_spearman_rho": within_subject_rho,
            "fold_maes": [round(m, 4) for m in fold_maes],
        },
        "subgroup_metrics": subgroup_metrics,
    }


def load_uci_telemonitoring_csv(
    csv_path: Path,
    *,
    target_column: str = "motor_UPDRS",
) -> list[SubjectRecord]:
    """Load a locally downloaded UCI Parkinson's Telemonitoring CSV (CC BY 4.0)."""
    feature_cols = [
        "Jitter(%)",
        "Jitter(Abs)",
        "Shimmer",
        "Shimmer(dB)",
        "NHR",
        "HNR",
        "RPDE",
        "DFA",
        "PPE",
    ]
    records: list[SubjectRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            subject_id = f"uci_subj_{row['subject#'].strip()}"
            sex_label = "female" if row.get("sex", "0").strip() == "1" else "male"
            age_val = float(row.get("age", "65"))
            age_band = "age_65_plus" if age_val >= 65 else "age_under_65"
            feats = {col: float(row[col]) for col in feature_cols if col in row}
            records.append(
                SubjectRecord(
                    subject_id=subject_id,
                    features=feats,
                    target=float(row[target_column]),
                    subgroup=f"{sex_label}_{age_band}",
                )
            )
    return records


def generate_synthetic_longitudinal_cohort(
    *,
    n_subjects: int = 25,
    sessions_per_subject: int = 6,
    seed: int = 42,
) -> list[SubjectRecord]:
    """Generate a synthetic longitudinal cohort to test the harness without real patients."""
    rng = random.Random(seed)
    records: list[SubjectRecord] = []
    subgroups = ["device_ios", "device_android", "device_desktop"]

    for s_idx in range(n_subjects):
        sid = f"synth_subj_{s_idx:03d}"
        base_severity = rng.uniform(10.0, 35.0)
        slope = rng.uniform(0.3, 1.8)
        subgroup = subgroups[s_idx % len(subgroups)]

        for t in range(sessions_per_subject):
            latent = base_severity + slope * t + rng.gauss(0.0, 0.8)
            iti_median_ms = 210.0 + 4.5 * latent + rng.gauss(0.0, 8.0)
            iti_cv = 0.06 + 0.004 * latent + rng.gauss(0.0, 0.01)
            jitter_pct = 0.35 + 0.03 * latent + rng.gauss(0.0, 0.08)
            shimmer_pct = 1.2 + 0.09 * latent + rng.gauss(0.0, 0.2)

            records.append(
                SubjectRecord(
                    subject_id=sid,
                    features={
                        "iti_median_ms": round(iti_median_ms, 3),
                        "iti_cv": round(max(0.01, iti_cv), 4),
                        "jitter_local_pct": round(max(0.05, jitter_pct), 4),
                        "shimmer_local_pct": round(max(0.1, shimmer_pct), 4),
                    },
                    target=round(latent, 3),
                    subgroup=subgroup,
                )
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline subject-disjoint ML evaluation harness (research/technical only)."
    )
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic cohort benchmark.")
    parser.add_argument("--uci-csv", type=Path, help="Path to local UCI Telemonitoring CSV.")
    parser.add_argument("--folds", type=int, default=5, help="Number of GroupKFold splits.")
    args = parser.parse_args()

    if args.uci_csv:
        records = load_uci_telemonitoring_csv(args.uci_csv)
        label = f"UCI Telemonitoring ({args.uci_csv.name})"
    else:
        records = generate_synthetic_longitudinal_cohort()
        label = "Synthetic Longitudinal Cohort (Technical Verification Only)"

    report = run_subject_wise_benchmark(records, dataset_label=label, n_splits=args.folds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
