"""
Adaptive PCOS Next-Period Date Prediction & Clinical Summary Engine.

Combines:
- Quantile XGBoost models (p10, p50, p90) trained on patient-grouped longitudinal data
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


def _validate_triggers(stress: float, sleep: float, meds: int) -> None:
    if not 1 <= stress <= 10:
        raise ValueError(f"stress_level must be between 1 and 10, got {stress}")
    if not 1 <= sleep <= 5:
        raise ValueError(f"sleep_quality must be between 1 and 5, got {sleep}")
    if meds not in (0, 1):
        raise ValueError(f"medication_taken must be 0 or 1, got {meds}")


def predict_next_period(
    start_dates: list[str | date],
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
    Predict the next period start date and 80% expected date window.

    Works with 1+ logged period start dates, optionally enhanced by triggers
    (stress, sleep, medication) and ovulation detection.
    """
    _validate_triggers(current_stress, current_sleep, current_meds)
    sorted_dates, cycle_lengths = dates_to_cycles(start_dates)
    last_period = sorted_dates[-1]
    as_of = parse_iso_date(as_of_date) if as_of_date else date.today()
    if as_of < last_period:
        as_of = last_period

    factors: list[str] = []
    bundle = load_model_bundle(model_path)

    stress_adj = max(0.0, current_stress - 6.0) * 1.1
    sleep_adj = max(0.0, 3.0 - current_sleep) * 1.4
    med_adj = -2.5 if current_meds == 1 else 0.0
    trigger_delta = stress_adj + sleep_adj + med_adj

    if not cycle_lengths:
        # Cold start: only 1 period date logged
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
            # Graceful fallback if model file is missing
            ml_p50 = personal_med + trigger_delta
            ml_p10 = ml_p50 - max(5.0, personal_std * 1.1)
            ml_p90 = ml_p50 + max(7.0, personal_std * 1.5)

        if len(cycle_lengths) == 1:
            prior_p50 = 0.55 * cycle_lengths[0] + 0.45 * 38.0 + trigger_delta
            p50 = 0.5 * ml_p50 + 0.5 * prior_p50
            p10 = min(ml_p10, p50 - 7.0)
            p90 = max(ml_p90, p50 + 11.0)
            factors.append(
                f"Blended your 1 observed cycle ({cycle_lengths[0]} days) with clinical PCOS priors."
            )
        else:
            # Blend ML quantile forecast with personal rolling median for outlier resilience
            p50 = 0.75 * ml_p50 + 0.25 * (personal_med + 0.5 * trigger_delta)
            p10 = min(ml_p10, p50 - 3.0)
            p90 = max(ml_p90, p50 + 4.0)
            factors.append(
                f"Analyzed {len(cycle_lengths)} past cycles (recent median {personal_med:.0f} days, "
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

    # Optional ovulation lock-in: luteal phase is typically 11-16 days post-ovulation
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

    # Mid-cycle conditional re-forecasting if today is already past predicted p50
    current_cycle_day = (as_of - last_period).days
    is_delayed = False
    if current_cycle_day >= round(p50):
        is_delayed = True
        remaining_pad = 3.0 if ovulation_locked else max(4.0, min(10.0, 0.25 * (p90 - p10)))
        p10 = float(max(current_cycle_day, round(p10)))
        p50 = float(current_cycle_day + round(remaining_pad))
        p90 = float(max(p90, p50 + (4.0 if ovulation_locked else 9.0)))
        factors.append(
            f"Conditional update: today is Cycle Day {current_cycle_day} (past initial median). "
            "Re-forecasted upcoming window from today forward."
        )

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
    win_start_dt = last_period + timedelta(days=min_days)
    win_end_dt = last_period + timedelta(days=max_days)

    return {
        "last_period_date": last_period.isoformat(),
        "as_of_date": as_of.isoformat(),
        "current_cycle_day": current_cycle_day,
        "completed_cycles_count": len(cycle_lengths),
        "predicted_cycle_length": med_days,
        "window_min_days": min_days,
        "window_max_days": max_days,
        "expected_date": expected_dt.isoformat(),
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
    Each record expects at least 'start_date', plus optional 'stress_level',
    'sleep_quality', and 'medication_taken'.
    """
    if not records:
        return {
            "total_logged_periods": 0,
            "completed_cycles": 0,
            "message": "Log at least 2 period start dates to generate cycle statistics.",
        }

    ordered = sorted(records, key=lambda r: parse_iso_date(r["start_date"]))
    dates, lengths = dates_to_cycles([r["start_date"] for r in ordered])

    if not lengths:
        return {
            "total_logged_periods": len(dates),
            "completed_cycles": 0,
            "first_logged_date": dates[0].isoformat(),
            "last_logged_date": dates[-1].isoformat(),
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
        "prolonged_cycles_gt_45d": prolonged_count,
        "short_cycles_lt_21d": short_count,
        "high_variability_flag": bool(cycle_range > 9 or std_days > 7.0),
        "high_stress_avg_days": round(float(np.mean(high_stress_cycles)), 1) if high_stress_cycles else None,
        "normal_stress_avg_days": round(float(np.mean(normal_stress_cycles)), 1) if normal_stress_cycles else None,
        "medicated_avg_days": round(float(np.mean(med_cycles)), 1) if med_cycles else None,
        "unmedicated_avg_days": round(float(np.mean(unmed_cycles)), 1) if unmed_cycles else None,
    }
