"""
Tests for feature extraction, patient-grouped splitting (zero data leakage),
and quantile XGBoost training + baseline benchmarking.
"""

from pathlib import Path
import pandas as pd
import pytest

from features import dates_to_cycles, extract_features
from generate_data import generate_dataset
from model_training import build_training_matrices, split_by_patient, train_model


def test_dates_to_cycles_sorts_and_computes_lengths():
    """Verify unsorted ISO dates are sorted and cycle lengths derived accurately."""
    dates, lengths = dates_to_cycles(["2026-11-30", "2026-09-21", "2026-10-29"])
    assert [d.isoformat() for d in dates] == ["2026-09-21", "2026-10-29", "2026-11-30"]
    assert lengths == [38, 32]


def test_dates_to_cycles_rejects_duplicates_and_out_of_range():
    """Verify duplicate dates and implausible cycle gaps raise ValueError."""
    with pytest.raises(ValueError, match="Duplicate"):
        dates_to_cycles(["2026-11-30", "2026-11-30"])

    with pytest.raises(ValueError, match="between 15 and 200"):
        dates_to_cycles(["2026-11-20", "2026-11-30"])


def test_extract_features_handles_cold_start_single_cycle():
    """Verify feature extractor works cleanly even with 1 cycle length."""
    vec = extract_features([42], current_stress=8.0, current_sleep=2.0, current_meds=1)
    assert vec.shape == (22,)
    assert vec[0] == 42.0


def test_split_by_patient_has_zero_data_leakage(tmp_path: Path):
    """Ensure train, validation, and test splits share zero patient_ids."""
    csv_path = tmp_path / "mini.csv"
    df = generate_dataset(num_patients=30, num_cycles=12, seed=7, output_filename=str(csv_path))
    X, y, groups, baseline = build_training_matrices(df)
    splits = split_by_patient(X, y, groups, baseline, random_state=7)

    train_p = set(splits["g_train"].tolist())
    val_p = set(splits["g_val"].tolist())
    test_p = set(splits["g_test"].tolist())

    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)
    assert len(train_p) + len(val_p) + len(test_p) == 30


def test_train_model_produces_metrics_and_beats_or_matches_baseline(tmp_path: Path):
    """Verify end-to-end training saves model bundle and beats naive 3-cycle mean."""
    csv_path = tmp_path / "sim.csv"
    model_path = tmp_path / "model.pkl"
    metrics_path = tmp_path / "metrics.json"

    generate_dataset(num_patients=120, num_cycles=18, seed=42, output_filename=str(csv_path))
    metrics = train_model(
        data_path=str(csv_path),
        model_path=str(model_path),
        metrics_path=str(metrics_path),
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert metrics["model_mae_days"] <= metrics["baseline_mae_days"]
    assert 60.0 <= metrics["interval_80_coverage_pct"] <= 95.0
