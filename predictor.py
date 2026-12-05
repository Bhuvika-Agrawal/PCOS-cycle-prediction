"""
Adaptive PCOS Next-Period Date Prediction & Clinical Summary Engine.

Combines:
- Quantile XGBoost models (p10, p50, p90) trained on patient-grouped longitudinal data
- Normal menstrual bleeding duration awareness (3-7 days, typical 5 days)
- Automatic current-vs-past cycle detection (active bleeding vs ongoing cycle vs delayed)
- Cold-start clinical PCOS priors when only 1-2 dates are logged
- Ovulation / luteal-phase lock-in when ovulation signs are logged
- Mid-cycle conditional re-forecasting when the current cycle passes median length
- Doctor-ready clinical summary & trigger correlation statistics
"""

from datetime import date, timedelta
import os
import pickle
import numpy as np

from features import dates_to_cycles, extract_features, parse_iso_date

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pcos_model.pkl")
DEFAULT_PERIOD_DURATION_DAYS = 5

_MODEL_CACHE: dict[str, dict] = {}


def load_model_bundle(model_path: str = DEFAULT_MODEL_PATH) -> dict | None:
    """Load and cache the trained quantile model bundle if present on disk."""
    abs_path = os.path.abspath(model_path)
    if abs_path in _MODEL_CACHE:
        return _MODEL_CACHE[abs_path]
    if not os.path.exists(abs_path):
        return None
    with open(abs_path, "rb") as f:
        bundle = pickle.load(f)
    _MODEL_CACHE[abs_path] = bundle
    return bundle


def _validate_triggers(stress: float, sleep: float, meds: int, duration: int) -> None:
    if not 1 <= stress <= 10:
        raise ValueError(f"stress_level must be between 1 and 10, got {stress}")
    if not 1 <= sleep <= 5:
        raise ValueError(f"sleep_quality must be between 1 and 5, got {sleep}")
    if meds not in (0, 1):
        raise ValueError(f"medication_taken must be 0 or 1, got {meds}")
    if not 1 <= duration <= 14:
        raise ValueError(f"period_duration_days must be between 1 and 14, got {duration}")


def predict_next_period(
    start_dates: list[str | date],
    period_durations: list[int] | None = None,
    default_period_duration: int = DEFAULT_PERIOD_DURATION_DAYS,
    stress_levels: list[float] | None = None,
    sleep_qualities: list[float] | None = None,
    medications: list[int] | None = None,
    current_stress: float = 5.0,
    current_sleep: float = 3.0,
    current_meds: int = 0,
    ovulation_date: str | date | None = None,
    as_of_date: str | date | None = None,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict:
    """
    Predict the next period start date, expected bleeding span, and 80% window.

    Automatically detects whether the latest logged start date represents an
    active period (within normal/logged bleeding days), an ongoing cycle, or a
    delayed ongoing cycle relative to as_of_date.
    """
    _validate_triggers(current_stress, current_sleep, current_meds, default_period_duration)
    sorted_dates, cycle_lengths = dates_to_cycles(start_dates)
    last_period = sorted_dates[-1]
    as_of = parse_iso_date(as_of_date) if as_of_date else date.today()
    if as_of < last_period:
        raise ValueError(
            f"Period start date {last_period.isoformat()} cannot be after reference date {as_of.isoformat()}."
        )

    valid_durations = [int(d) for d in (period_durations or []) if 1 <= int(d) <= 14]
    current_period_duration = valid_durations[-1] if valid_durations else default_period_duration
    expected_duration = (
        int(np.clip(round(float(np.median(valid_durations))), 3, 8))
        if valid_durations
        else default_period_duration
    )

    days_since_start = (as_of - last_period).days
    is_currently_on_period = 0 <= days_since_start < current_period_duration
    current_period_day = (days_since_start + 1) if is_currently_on_period else None
    current_period_end = last_period + timedelta(days=current_period_duration - 1)

    factors: list[str] = []
    if is_currently_on_period:
        factors.append(
            f"Active period detected: Day {current_period_day} of ~{current_period_duration} bleeding days "
            f"(normal periods last 3–7 days; expected to finish around {current_period_end.isoformat()})."
        )
    else:
        factors.append(
            f"Current ongoing cycle (Day {days_since_start} since {last_period.isoformat()}; "
            f"last period likely ended around {current_period_end.isoformat()})."
        )

    bundle = load_model_bundle(model_path)

    stress_adj = max(0.0, current_stress - 6.0) * 1.1
    sleep_adj = max(0.0, 3.0 - current_sleep) * 1.4
    med_adj = -2.5 if current_meds == 1 else 0.0
    trigger_delta = stress_adj + sleep_adj + med_adj

    if not cycle_lengths:
        p50 = 38.0 + trigger_delta
        p10 = max(24.0, p50 - 9.0)
        p90 = min(75.0, p50 + 16.0)
        irregularity_index = 0.25
        factors.append("Cold-start clinical PCOS baseline (only 1 period start date logged so far).")
    else:
        feat = extract_features(
            history_cycles=cycle_lengths,
            history_stress=stress_levels,
            history_sleep=sleep_qualities,
            history_meds=medications,
            current_stress=current_stress,
            current_sleep=current_sleep,
            current_meds=current_meds,
            cycle_start_month=last_period.month,
        )

        personal_med = float(np.median(cycle_lengths[-6:]))
        personal_std = float(np.std(cycle_lengths[-6:])) if len(cycle_lengths) >= 2 else 7.0
        irregularity_index = round(personal_std / max(personal_med, 1.0), 3)

        if bundle and "models" in bundle:
            x_row = feat.reshape(1, -1)
            ml_p10 = float(bundle["models"]["q10"].predict(x_row)[0])
            ml_p50 = float(bundle["models"]["q50"].predict(x_row)[0])
            ml_p90 = float(bundle["models"]["q90"].predict(x_row)[0])
        else:
            ml_p50 = personal_med + trigger_delta
            ml_p10 = ml_p50 - max(5.0, personal_std * 1.1)
            ml_p90 = ml_p50 + max(7.0, personal_std * 1.5)

        if len(cycle_lengths) == 1:
            prior_p50 = 0.55 * cycle_lengths[0] + 0.45 * 38.0 + trigger_delta
            p50 = 0.5 * ml_p50 + 0.5 * prior_p50
            p10 = min(ml_p10, p50 - 7.0)
            p90 = max(ml_p90, p50 + 11.0)
            factors.append(
                f"Blended your 1 past cycle ({cycle_lengths[0]} days) with clinical PCOS priors."
            )
        else:
            p50 = 0.75 * ml_p50 + 0.25 * (personal_med + 0.5 * trigger_delta)
            p10 = min(ml_p10, p50 - 3.0)
            p90 = max(ml_p90, p50 + 4.0)
            factors.append(
                f"Analyzed {len(cycle_lengths)} past completed cycles (recent median {personal_med:.0f} days, "
                f"std ±{personal_std:.1f} days)."
            )

    if stress_adj > 0:
        factors.append(f"Elevated stress ({current_stress}/10) shifted expectation +{stress_adj:.1f} days.")
    if sleep_adj > 0:
        factors.append(f"Poor sleep ({current_sleep}/5) shifted expectation +{sleep_adj:.1f} days.")
    if current_meds == 1:
        factors.append("Cycle-regulating medication logged (stabilizes prolonged cycle drift).")

    p10 = float(np.clip(p10, 21.0, 140.0))
    p50 = float(np.clip(p50, p10 + 1.0, 145.0))
    p90 = float(np.clip(p90, p50 + 2.0, 160.0))

    ovulation_locked = False
    if ovulation_date is not None:
        ov_date = parse_iso_date(ovulation_date)
        if ov_date < last_period:
            raise ValueError("ovulation_date cannot be earlier than the last period start date.")
        ov_day = (ov_date - last_period).days
        ovulation_locked = True
        p50 = float(ov_day + 14)
        p10 = float(max(21, ov_day + 11))
        p90 = float(max(p50 + 2, ov_day + 16))
        factors.append(
            f"Ovulation logged on Cycle Day {ov_day} ({ov_date.isoformat()}) → "
            "luteal-phase lock narrowed window to ±2–3 days."
        )

    is_delayed = False
    if days_since_start >= round(p50):
        is_delayed = True
        remaining_pad = 3.0 if ovulation_locked else max(4.0, min(10.0, 0.25 * (p90 - p10)))
        p10 = float(max(days_since_start, round(p10)))
        p50 = float(days_since_start + round(remaining_pad))
        p90 = float(max(p90, p50 + (4.0 if ovulation_locked else 9.0)))
        factors.append(
            f"Conditional update: today is Cycle Day {days_since_start} (past initial median). "
            "Re-forecasted upcoming window from today forward."
        )

    if is_currently_on_period:
        cycle_status = "current_period"
    elif is_delayed:
        cycle_status = "delayed_ongoing_cycle"
    else:
        cycle_status = "current_cycle"

    med_days = int(round(p50))
    min_days = int(max(21, round(p10)))
    max_days = int(max(med_days + 1, round(p90)))
    half_width = round((max_days - min_days) / 2.0, 1)

    if ovulation_locked or half_width <= 4.0:
        confidence_tier = "High"
    elif half_width <= 8.0:
        confidence_tier = "Moderate"
    else:
        confidence_tier = "Wide (High Variability)"

    expected_dt = last_period + timedelta(days=med_days)
    expected_end_dt = expected_dt + timedelta(days=expected_duration - 1)
    win_start_dt = last_period + timedelta(days=min_days)
    win_end_dt = last_period + timedelta(days=max_days)

    return {
        "last_period_date": last_period.isoformat(),
        "as_of_date": as_of.isoformat(),
        "current_cycle_day": days_since_start,
        "cycle_status": cycle_status,
        "is_currently_on_period": is_currently_on_period,
        "current_period_day": current_period_day,
        "current_period_end_date": current_period_end.isoformat(),
        "expected_period_duration_days": expected_duration,
        "completed_cycles_count": len(cycle_lengths),
        "predicted_cycle_length": med_days,
        "window_min_days": min_days,
        "window_max_days": max_days,
        "expected_date": expected_dt.isoformat(),
        "expected_end_date": expected_end_dt.isoformat(),
        "window_start": win_start_dt.isoformat(),
        "window_end": win_end_dt.isoformat(),
        "uncertainty_plus_minus_days": half_width,
        "confidence_tier": confidence_tier,
        "irregularity_index": irregularity_index,
        "ovulation_locked": ovulation_locked,
        "is_delayed_re_forecast": is_delayed,
        "factors_applied": factors,
    }


def build_clinical_summary(records: list[dict]) -> dict:
    """
    Build a doctor-visit clinical summary from saved cycle records.
    Includes cycle length variability and bleeding duration checks.
    """
    if not records:
        return {
            "total_logged_periods": 0,
            "completed_cycles": 0,
            "message": "Log at least 2 period start dates to generate cycle statistics.",
        }

    ordered = sorted(records, key=lambda r: parse_iso_date(r["start_date"]))
    dates, lengths = dates_to_cycles([r["start_date"] for r in ordered])
    durations = [int(r.get("period_duration_days") or DEFAULT_PERIOD_DURATION_DAYS) for r in ordered]
    prolonged_bleeding = sum(1 for d in durations if d > 7)

    if not lengths:
        return {
            "total_logged_periods": len(dates),
            "completed_cycles": 0,
            "first_logged_date": dates[0].isoformat(),
            "last_logged_date": dates[-1].isoformat(),
            "median_bleeding_days": round(float(np.median(durations)), 1),
            "prolonged_bleeding_gt_7d": prolonged_bleeding,
            "message": "Log at least 1 more period start date to compute cycle lengths.",
        }

    arr = np.array(lengths, dtype=float)
    prolonged_count = int(np.sum(arr > 45))
    short_count = int(np.sum(arr < 21))
    cycle_range = int(np.max(arr) - np.min(arr))
    std_days = round(float(np.std(arr)), 1)

    high_stress_cycles = [
        lengths[i]
        for i in range(len(lengths))
        if (ordered[i].get("stress_level") or 5) >= 7
    ]
    normal_stress_cycles = [
        lengths[i]
        for i in range(len(lengths))
        if (ordered[i].get("stress_level") or 5) < 7
    ]

    med_cycles = [
        lengths[i]
        for i in range(len(lengths))
        if int(ordered[i].get("medication_taken") or 0) == 1
    ]
    unmed_cycles = [
        lengths[i]
        for i in range(len(lengths))
        if int(ordered[i].get("medication_taken") or 0) == 0
    ]

    return {
        "total_logged_periods": len(dates),
        "completed_cycles": len(lengths),
        "first_logged_date": dates[0].isoformat(),
        "last_logged_date": dates[-1].isoformat(),
        "median_cycle_days": round(float(np.median(arr)), 1),
        "mean_cycle_days": round(float(np.mean(arr)), 1),
        "min_cycle_days": int(np.min(arr)),
        "max_cycle_days": int(np.max(arr)),
        "std_dev_days": std_days,
        "cycle_range_days": cycle_range,
        "median_bleeding_days": round(float(np.median(durations)), 1),
        "prolonged_bleeding_gt_7d": prolonged_bleeding,
        "prolonged_cycles_gt_45d": prolonged_count,
        "short_cycles_lt_21d": short_count,
        "high_variability_flag": bool(cycle_range > 9 or std_days > 7.0),
        "high_stress_avg_days": round(float(np.mean(high_stress_cycles)), 1) if high_stress_cycles else None,
        "normal_stress_avg_days": round(float(np.mean(normal_stress_cycles)), 1) if normal_stress_cycles else None,
        "medicated_avg_days": round(float(np.mean(med_cycles)), 1) if med_cycles else None,
        "unmedicated_avg_days": round(float(np.mean(unmed_cycles)), 1) if unmed_cycles else None,
    }
