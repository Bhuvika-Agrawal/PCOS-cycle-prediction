"""
Leak-Free Quantile ML Training & Benchmarking Pipeline.
- Splits strictly by patient_id (GroupShuffleSplit) across Train / Val / Test
- Uses Validation split (never Test) for early stopping
- Trains Quantile XGBoost regressors (p10, p50, p90) for prediction intervals
- Benchmarks against a naive 3-cycle rolling-mean baseline
"""

import json
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
import xgboost as xgb

from features import FEATURE_NAMES, extract_features


def build_training_matrices(df: pd.DataFrame, min_history: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build feature matrix X, target y, patient groups, and naive 3-cycle mean baseline.
    Creates progressive prefixes (1 cycle up to full history) so the model handles
    both short cold-start histories and long multi-year histories.
    """
    X_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    groups: list[int] = []
    baseline_preds: list[float] = []

    for patient_id, group in df.groupby("patient_id"):
        group = group.sort_values("cycle_id")
        cycles = group["cycle_length"].astype(int).tolist()
        stresses = group["stress_level_of_cycle"].astype(float).tolist()
        sleeps = group["sleep_quality"].astype(float).tolist() if "sleep_quality" in group else [3.0] * len(cycles)
        meds = group["medication_taken"].astype(int).tolist() if "medication_taken" in group else [0] * len(cycles)
        months = pd.to_datetime(group["start_date"]).dt.month.tolist()

        for idx in range(min_history, len(cycles)):
            hist_c = cycles[:idx]
            feat = extract_features(
                history_cycles=hist_c,
                history_stress=stresses[:idx],
                history_sleep=sleeps[:idx],
                history_meds=meds[:idx],
                current_stress=stresses[idx],
                current_sleep=sleeps[idx],
                current_meds=meds[idx],
                cycle_start_month=months[idx],
            )
            X_rows.append(feat)
            y_rows.append(float(cycles[idx]))
            groups.append(int(patient_id))
            baseline_preds.append(float(np.mean(hist_c[-3:])))

    return (
        np.vstack(X_rows),
        np.array(y_rows, dtype=np.float32),
        np.array(groups, dtype=np.int32),
        np.array(baseline_preds, dtype=np.float32),
    )


def split_by_patient(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    baseline: np.ndarray,
    random_state: int = 42,
) -> dict:
    """
    Split into Train (65%), Validation (15%), and Held-Out Test (20%) strictly by patient_id.
    """
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(X, y, groups))

    X_tv, y_tv, g_tv = X[train_val_idx], y[train_val_idx], groups[train_val_idx]
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1875, random_state=random_state + 1)
    train_rel_idx, val_rel_idx = next(gss_val.split(X_tv, y_tv, g_tv))

    train_idx = train_val_idx[train_rel_idx]
    val_idx = train_val_idx[val_rel_idx]

    return {
        "X_train": X[train_idx],
        "y_train": y[train_idx],
        "g_train": groups[train_idx],
        "X_val": X[val_idx],
        "y_val": y[val_idx],
        "g_val": groups[val_idx],
        "X_test": X[test_idx],
        "y_test": y[test_idx],
        "g_test": groups[test_idx],
        "baseline_test": baseline[test_idx],
    }


def _fit_quantile_model(alpha: float, X_train, y_train, X_val, y_val, random_state: int = 42) -> xgb.XGBRegressor:
    """Train a single XGBoost quantile regressor using validation early stopping."""
    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        n_estimators=800,
        learning_rate=0.04,
        max_depth=4,
        min_child_weight=8,
        subsample=0.85,
        colsample_bytree=0.85,
        early_stopping_rounds=40,
        random_state=random_state,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def train_model(
    data_path: str = "synthetic_pcos_cycle_data.csv",
    model_path: str = "pcos_model.pkl",
    metrics_path: str = "model_metrics.json",
    random_state: int = 42,
) -> dict:
    """Train quantile PCOS cycle predictors and benchmark against naive rolling baseline."""
    df = pd.read_csv(data_path)
    X, y, groups, baseline = build_training_matrices(df)
    splits = split_by_patient(X, y, groups, baseline, random_state=random_state)

    models = {
        "q10": _fit_quantile_model(0.10, splits["X_train"], splits["y_train"], splits["X_val"], splits["y_val"], random_state),
        "q50": _fit_quantile_model(0.50, splits["X_train"], splits["y_train"], splits["X_val"], splits["y_val"], random_state),
        "q90": _fit_quantile_model(0.90, splits["X_train"], splits["y_train"], splits["X_val"], splits["y_val"], random_state),
    }

    y_test = splits["y_test"]
    raw_p10 = models["q10"].predict(splits["X_test"])
    raw_p50 = models["q50"].predict(splits["X_test"])
    raw_p90 = models["q90"].predict(splits["X_test"])

    # Enforce monotonic quantiles
    p50 = raw_p50
    p10 = np.minimum(raw_p10, p50)
    p90 = np.maximum(raw_p90, p50)

    baseline_test = splits["baseline_test"]
    model_mae = float(mean_absolute_error(y_test, p50))
    model_rmse = float(root_mean_squared_error(y_test, p50))
    baseline_mae = float(mean_absolute_error(y_test, baseline_test))
    baseline_rmse = float(root_mean_squared_error(y_test, baseline_test))

    within_7_days = float(np.mean(np.abs(y_test - p50) <= 7.0))
    baseline_within_7 = float(np.mean(np.abs(y_test - baseline_test) <= 7.0))
    interval_coverage_80 = float(np.mean((y_test >= p10) & (y_test <= p90)))
    median_interval_width = float(np.median(p90 - p10))

    metrics = {
        "train_patients": int(len(set(splits["g_train"]))),
        "val_patients": int(len(set(splits["g_val"]))),
        "test_patients": int(len(set(splits["g_test"]))),
        "test_samples": int(len(y_test)),
        "model_mae_days": round(model_mae, 2),
        "model_rmse_days": round(model_rmse, 2),
        "baseline_mae_days": round(baseline_mae, 2),
        "baseline_rmse_days": round(baseline_rmse, 2),
        "mae_improvement_days": round(baseline_mae - model_mae, 2),
        "within_7_days_pct": round(within_7_days * 100, 1),
        "baseline_within_7_days_pct": round(baseline_within_7 * 100, 1),
        "interval_80_coverage_pct": round(interval_coverage_80 * 100, 1),
        "median_window_width_days": round(median_interval_width, 1),
    }

    bundle = {
        "models": models,
        "feature_names": FEATURE_NAMES,
        "metrics": metrics,
        "version": "2.0.0",
    }

    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    print("Training leak-free quantile PCOS cycle prediction models...")
    results = train_model()
    print(json.dumps(results, indent=2))
