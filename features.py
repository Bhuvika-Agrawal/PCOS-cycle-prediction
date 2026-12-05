"""
Shared Feature Engineering & Date-to-Cycle Utilities.
Used identically by both training (model_training.py) and inference (predictor.py)
to guarantee zero train-serving skew.
"""

from datetime import date, datetime
import math
from typing import Iterable
import numpy as np

FEATURE_NAMES = [
    "last_cycle_len",
    "prev_cycle_len",
    "prev2_cycle_len",
    "ewma_cycle",
    "rolling_mean_3",
    "rolling_median_6",
    "rolling_std_6",
    "rolling_mad_6",
    "min_cycle",
    "max_cycle",
    "irregularity_ratio",
    "recent_trend",
    "history_count",
    "current_stress",
    "mean_stress_3",
    "high_stress_flag",
    "current_sleep",
    "poor_sleep_flag",
    "current_meds",
    "med_consistency_3",
    "month_sin",
    "month_cos",
]

MIN_VALID_CYCLE_DAYS = 15
MAX_VALID_CYCLE_DAYS = 200


def parse_iso_date(value: str | date) -> date:
    """Parse an ISO YYYY-MM-DD string or date object into a datetime.date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid date value: {value!r}")
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Date must be in YYYY-MM-DD format, got {value!r}") from exc


def dates_to_cycles(start_dates: Iterable[str | date]) -> tuple[list[date], list[int]]:
    """
    Sort and validate period start dates, returning (sorted_dates, cycle_lengths).

    Raises ValueError if fewer than 1 date is supplied, duplicate dates exist,
    or any derived cycle length falls outside [15, 200] days.
    """
    parsed = [parse_iso_date(d) for d in start_dates]
    if not parsed:
        raise ValueError("At least 1 period start date is required.")

    sorted_dates = sorted(parsed)
    for i in range(1, len(sorted_dates)):
        if sorted_dates[i] == sorted_dates[i - 1]:
            raise ValueError(f"Duplicate period start date: {sorted_dates[i].isoformat()}")

    cycle_lengths: list[int] = []
    for i in range(1, len(sorted_dates)):
        gap = (sorted_dates[i] - sorted_dates[i - 1]).days
        if gap < MIN_VALID_CYCLE_DAYS or gap > MAX_VALID_CYCLE_DAYS:
            raise ValueError(
                f"Cycle length between {sorted_dates[i - 1]} and {sorted_dates[i]} "
                f"is {gap} days (expected between {MIN_VALID_CYCLE_DAYS} and {MAX_VALID_CYCLE_DAYS})."
            )
        cycle_lengths.append(gap)

    return sorted_dates, cycle_lengths


def _ewma(values: list[float], alpha: float = 0.45) -> float:
    """Compute exponentially weighted moving average favoring recent cycles."""
    score = float(values[0])
    for val in values[1:]:
        score = alpha * float(val) + (1.0 - alpha) * score
    return score


def extract_features(
    history_cycles: list[int],
    history_stress: list[float] | None = None,
    history_sleep: list[float] | None = None,
    history_meds: list[int] | None = None,
    current_stress: float = 5.0,
    current_sleep: float = 3.0,
    current_meds: int = 0,
    cycle_start_month: int = 6,
) -> np.ndarray:
    """
    Build a fixed-length feature vector from variable-length cycle history (1+ cycles).
    """
    if not history_cycles:
        raise ValueError("history_cycles must contain at least 1 cycle length.")

    cycles = [float(c) for c in history_cycles]
    last_len = cycles[-1]
    prev_len = cycles[-2] if len(cycles) >= 2 else last_len
    prev2_len = cycles[-3] if len(cycles) >= 3 else prev_len

    recent_3 = cycles[-3:]
    recent_6 = cycles[-6:]

    ewma_val = _ewma(recent_6)
    mean_3 = float(np.mean(recent_3))
    median_6 = float(np.median(recent_6))
    std_6 = float(np.std(recent_6)) if len(recent_6) >= 2 else 6.0
    mad_6 = float(np.median(np.abs(np.array(recent_6) - median_6))) if len(recent_6) >= 2 else 4.0
    min_c = float(np.min(recent_6))
    max_c = float(np.max(recent_6))
    irregularity = std_6 / max(mean_3, 1.0)
    trend = last_len - median_6

    stress_hist = [float(s) for s in (history_stress or [])][-3:]
    mean_stress_3 = float(np.mean(stress_hist)) if stress_hist else float(current_stress)
    high_stress = 1.0 if current_stress >= 7.0 else 0.0

    poor_sleep = 1.0 if current_sleep <= 2.0 else 0.0

    med_hist = [int(m) for m in (history_meds or [])][-3:]
    med_consistency_3 = float(np.mean(med_hist)) if med_hist else float(current_meds)

    angle = 2.0 * math.pi * ((cycle_start_month - 1) / 12.0)

    return np.array(
        [
            last_len,
            prev_len,
            prev2_len,
            ewma_val,
            mean_3,
            median_6,
            std_6,
            mad_6,
            min_c,
            max_c,
            irregularity,
            trend,
            float(len(cycles)),
            float(current_stress),
            mean_stress_3,
            high_stress,
            float(current_sleep),
            poor_sleep,
            float(current_meds),
            med_consistency_3,
            math.sin(angle),
            math.cos(angle),
        ],
        dtype=np.float32,
    )
