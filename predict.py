"""
CLI Wrapper for PCOS Next-Period Date Prediction.
Preserves simple programmatic & command-line usage alongside the FastAPI app.
"""

import argparse
import json
from predictor import predict_next_period


def predict_next_cycle_from_dates(
    period_start_dates: list[str],
    current_stress: float = 5.0,
    current_sleep: float = 3.0,
    current_meds: int = 0,
    ovulation_date: str | None = None,
    as_of_date: str | None = None,
) -> dict:
    """Predict the next period date and window from past period start dates."""
    return predict_next_period(
        start_dates=period_start_dates,
        current_stress=current_stress,
        current_sleep=current_sleep,
        current_meds=current_meds,
        ovulation_date=ovulation_date,
        as_of_date=as_of_date,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict next period date for irregular PCOS cycles.")
    parser.add_argument(
        "--dates",
        nargs="+",
        default=["2026-07-12", "2026-08-29", "2026-10-14", "2026-11-30"],
        help="Past period start dates in YYYY-MM-DD format.",
    )
    parser.add_argument("--stress", type=float, default=6.0, help="Current stress level (1-10).")
    parser.add_argument("--sleep", type=float, default=3.0, help="Current sleep quality (1-5).")
    parser.add_argument("--meds", type=int, default=0, choices=[0, 1], help="Medication taken (0 or 1).")
    parser.add_argument("--ovulation", type=str, default=None, help="Optional ovulation date (YYYY-MM-DD).")
    parser.add_argument("--as-of", type=str, default=None, help="Reference date (YYYY-MM-DD).")
    args = parser.parse_args()

    result = predict_next_cycle_from_dates(
        period_start_dates=args.dates,
        current_stress=args.stress,
        current_sleep=args.sleep,
        current_meds=args.meds,
        ovulation_date=args.ovulation,
        as_of_date=args.as_of,
    )
    print(json.dumps(result, indent=2))
