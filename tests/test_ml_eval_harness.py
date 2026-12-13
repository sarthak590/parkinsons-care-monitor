"""Tests for Milestone 6 (Part 6B): subject-disjoint ML evaluation harness & zero-leakage checks."""

import importlib.util
import sys
from pathlib import Path

import pytest

HARNESS_PATH = Path(__file__).resolve().parents[1] / "research" / "eval_harness.py"
_spec = importlib.util.spec_from_file_location("eval_harness", HARNESS_PATH)
assert _spec is not None and _spec.loader is not None
eval_harness = importlib.util.module_from_spec(_spec)
sys.modules["eval_harness"] = eval_harness
_spec.loader.exec_module(eval_harness)


def test_subject_leakage_assertion_catches_overlapping_subjects() -> None:
    rec_a1 = eval_harness.SubjectRecord("subj_1", {"f1": 1.0}, 10.0)
    rec_a2 = eval_harness.SubjectRecord("subj_1", {"f1": 2.0}, 12.0)
    rec_b1 = eval_harness.SubjectRecord("subj_2", {"f1": 3.0}, 15.0)

    # Disjoint subjects pass cleanly
    eval_harness.assert_zero_subject_leakage([rec_a1, rec_a2], [rec_b1])

    # Any shared subject between train and test MUST fail loudly
    with pytest.raises(eval_harness.SubjectLeakageError):
        eval_harness.assert_zero_subject_leakage([rec_a1], [rec_a2, rec_b1])


def test_group_kfold_synthetic_benchmark_has_zero_leakage_and_subgroup_metrics() -> None:
    cohort = eval_harness.generate_synthetic_longitudinal_cohort(
        n_subjects=25, sessions_per_subject=6, seed=42
    )
    report = eval_harness.run_subject_wise_benchmark(
        cohort,
        dataset_label="Synthetic Test Cohort",
        n_splits=5,
        alpha=1.0,
    )

    assert report["clinically_validated"] is False
    assert "NOT CLINICALLY VALIDATED" in report["disclaimer"]
    assert report["n_subjects"] == 25
    assert report["n_records"] == 150
    assert report["overall_metrics"]["spearman_rho"] > 0.85
    assert report["overall_metrics"]["within_subject_spearman_rho"] > 0.65
    assert set(report["subgroup_metrics"].keys()) == {
        "device_android",
        "device_desktop",
        "device_ios",
    }


def test_uci_telemonitoring_csv_loader_runs_subject_wise_cv(tmp_path: Path) -> None:
    csv_path = tmp_path / "parkinsons_updrs.data"
    header = (
        "subject#,age,sex,test_time,motor_UPDRS,total_UPDRS,"
        "Jitter(%),Jitter(Abs),Shimmer,Shimmer(dB),NHR,HNR,RPDE,DFA,PPE\n"
    )
    rows = []
    for subj in range(1, 11):
        sex = subj % 2
        age = 60 + subj
        for session in range(3):
            updrs = 15.0 + subj * 1.5 + session * 0.8
            jitter = 0.004 + updrs * 0.0002
            shimmer = 0.02 + updrs * 0.001
            rows.append(
                f"{subj},{age},{sex},{session * 10},{updrs:.2f},{updrs + 5:.2f},"
                f"{jitter:.5f},{jitter / 100:.6f},{shimmer:.5f},0.25,0.015,21.5,0.5,0.7,0.2\n"
            )
    csv_path.write_text(header + "".join(rows), encoding="utf-8")

    records = eval_harness.load_uci_telemonitoring_csv(csv_path)
    assert len(records) == 30

    report = eval_harness.run_subject_wise_benchmark(
        records,
        dataset_label="Mock UCI Format Test",
        n_splits=5,
    )
    assert report["n_subjects"] == 10
    assert report["clinically_validated"] is False
    assert report["overall_metrics"]["mae"] < 2.0
