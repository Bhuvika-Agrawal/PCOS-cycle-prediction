"""
Tests for adaptive next-period date prediction, ovulation lock-in,
mid-cycle conditional re-forecasting, and clinical summary generation.
"""

from datetime import date, timedelta
import pytest

from predictor import build_clinical_summary, predict_next_period


def test_predict_nov_30_example_returns_valid_dates_and_window():
    """Verify prediction from dates ending 2026-11-30 returns ordered future dates."""
    res = predict_next_period(
        start_dates=["2026-08-08", "2026-09-21", "2026-10-29", "2026-11-30"],
        current_stress=6.0,
        current_sleep=3.0,
        current_meds=1,
        as_of_date="2026-12-05",
    )
    assert res["last_period_date"] == "2026-11-30"
    assert res["current_cycle_day"] == 5
    assert res["completed_cycles_count"] == 3
    assert date.fromisoformat(res["window_start"]) <= date.fromisoformat(res["expected_date"])
    assert date.fromisoformat(res["expected_date"]) <= date.fromisoformat(res["window_end"])
    assert res["expected_date"] > "2026-11-30"


def test_cold_start_works_with_single_date():
    """Verify prediction gracefully handles only 1 logged period date."""
    res = predict_next_period(
        start_dates=["2026-11-30"],
        current_stress=5.0,
        current_sleep=3.0,
        as_of_date="2026-12-05",
    )
    assert res["completed_cycles_count"] == 0
    assert res["predicted_cycle_length"] >= 21
    assert res["confidence_tier"] == "Wide (High Variability)"


def test_ovulation_date_narrows_window_to_luteal_phase():
    """Logging ovulation should lock luteal window (~14 days post-ovulation) and raise confidence."""
    without_ov = predict_next_period(
        start_dates=["2026-07-10", "2026-08-29", "2026-10-12", "2026-11-30"],
        as_of_date="2026-12-26",
    )
    with_ov = predict_next_period(
        start_dates=["2026-07-10", "2026-08-29", "2026-10-12", "2026-11-30"],
        ovulation_date="2026-12-24",
        as_of_date="2026-12-26",
    )
    assert with_ov["ovulation_locked"] is True
    assert with_ov["confidence_tier"] == "High"
    assert with_ov["expected_date"] == (date(2026, 12, 24) + timedelta(days=14)).isoformat()
    assert with_ov["uncertainty_plus_minus_days"] <= without_ov["uncertainty_plus_minus_days"]


def test_mid_cycle_conditional_reforecast_never_predicts_past():
    """When as_of_date passes initial median, forecast shifts forward from today."""
    res = predict_next_period(
        start_dates=["2026-09-10", "2026-10-20", "2026-11-30"],
        as_of_date="2027-01-25",  # Day 56, well past ~40-day median
    )
    assert res["is_delayed_re_forecast"] is True
    assert res["expected_date"] > "2027-01-25"
    assert date.fromisoformat(res["window_start"]) >= date(2027, 1, 25)


def test_active_period_and_normal_duration_detection():
    """Verify active bleeding vs ongoing cycle vs past cycle and bleeding duration span."""
    # Day 3 of an active 5-day period
    active = predict_next_period(
        start_dates=["2026-09-10", "2026-10-20", "2026-12-03"],
        period_durations=[5, 5, 5],
        as_of_date="2026-12-05",
    )
    assert active["cycle_status"] == "current_period"
    assert active["is_currently_on_period"] is True
    assert active["current_period_day"] == 3
    assert active["current_period_end_date"] == "2026-12-07"
    assert active["expected_period_duration_days"] == 5
    assert (
        date.fromisoformat(active["expected_end_date"])
        - date.fromisoformat(active["expected_date"])
    ).days == 4

    # Day 15 of ongoing cycle (past bleeding days)
    ongoing = predict_next_period(
        start_dates=["2026-09-10", "2026-10-20", "2026-11-20"],
        period_durations=[5, 5, 5],
        as_of_date="2026-12-05",
    )
    assert ongoing["cycle_status"] == "current_cycle"
    assert ongoing["is_currently_on_period"] is False
    assert ongoing["current_period_day"] is None


def test_invalid_inputs_raise_clear_errors():
    """Verify bounds, future start dates, and chronological validation raise ValueError."""
    with pytest.raises(ValueError, match="stress_level"):
        predict_next_period(["2026-11-30"], current_stress=15)

    with pytest.raises(ValueError, match="ovulation_date"):
        predict_next_period(["2026-11-30"], ovulation_date="2026-11-15")

    with pytest.raises(ValueError, match="cannot be after reference date"):
        predict_next_period(["2026-12-10"], as_of_date="2026-12-05")


def test_build_clinical_summary():
    """Verify doctor-ready clinical summary statistics."""
    records = [
        {"start_date": "2026-07-01", "stress_level": 8, "medication_taken": 0},
        {"start_date": "2026-08-25", "stress_level": 4, "medication_taken": 1},  # 55d
        {"start_date": "2026-10-01", "stress_level": 5, "medication_taken": 1},  # 37d
        {"start_date": "2026-11-08", "stress_level": 4, "medication_taken": 1},  # 38d
    ]
    summary = build_clinical_summary(records)
    assert summary["completed_cycles"] == 3
    assert summary["prolonged_cycles_gt_45d"] == 1
    assert summary["min_cycle_days"] == 37
    assert summary["max_cycle_days"] == 55
    assert summary["high_variability_flag"] is True
    assert summary["high_stress_avg_days"] == 55.0
