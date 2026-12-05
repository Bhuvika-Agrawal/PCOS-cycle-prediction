"""
FastAPI Backend + Dashboard Server for PCOS Next-Period Date Predictor.
"""

from contextlib import asynccontextmanager
import csv
from datetime import date
import io
import json
import os
import sqlite3

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from database import add_cycle, clear_cycles, delete_cycle, init_db, list_cycles, seed_demo_cycles
from features import dates_to_cycles
from predictor import DEFAULT_MODEL_PATH, build_clinical_summary, load_model_bundle, predict_next_period
from schemas import CycleCreate, CycleOut, PredictionResponse, StatelessPredictRequest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and warm up trained model bundle on startup."""
    init_db()
    load_model_bundle(DEFAULT_MODEL_PATH)
    yield


app = FastAPI(
    title="PCOS Next-Period Predictor API",
    description=(
        "Adaptive quantile ML + physiological predictor for irregular PCOS cycles. "
        "Predicts next period dates, 80% confidence windows, mid-cycle re-forecasts, "
        "and doctor-visit clinical summaries."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard():
    """Serve the web dashboard."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check():
    """Return service health, model status, and benchmark metrics."""
    bundle = load_model_bundle(DEFAULT_MODEL_PATH)
    metrics = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            metrics = json.load(f)
    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "metrics": metrics,
    }


@app.get("/api/cycles", response_model=list[CycleOut])
def get_cycles():
    """List all logged period start dates in chronological order."""
    return list_cycles()


@app.post("/api/cycles", response_model=CycleOut, status_code=201)
def create_cycle(payload: CycleCreate):
    """Log a new period start date and optional cycle context."""
    if date.fromisoformat(payload.start_date) > date.today():
        raise HTTPException(
            status_code=422,
            detail="Period start date cannot be in the future.",
        )

    existing = list_cycles()
    candidate_dates = [row["start_date"] for row in existing] + [payload.start_date]
    try:
        dates_to_cycles(candidate_dates)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if payload.ovulation_date and payload.ovulation_date < payload.start_date:
        raise HTTPException(
            status_code=422,
            detail="ovulation_date cannot be earlier than start_date.",
        )

    try:
        created = add_cycle(
            start_date=payload.start_date,
            period_duration_days=payload.period_duration_days,
            stress_level=payload.stress_level,
            sleep_quality=payload.sleep_quality,
            medication_taken=payload.medication_taken,
            ovulation_date=payload.ovulation_date,
            symptoms=payload.symptoms,
            notes=payload.notes,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Period start date already logged.") from exc

    for item in list_cycles():
        if item["id"] == created["id"]:
            return item
    return created


@app.delete("/api/cycles/{cycle_id}")
def remove_cycle(cycle_id: int):
    """Delete a logged period entry by ID."""
    if not delete_cycle(cycle_id):
        raise HTTPException(status_code=404, detail="Cycle record not found.")
    return {"deleted": True, "id": cycle_id}


@app.delete("/api/cycles")
def remove_all_cycles():
    """Clear all logged period entries."""
    count = clear_cycles()
    return {"deleted_count": count}


@app.post("/api/demo-data", response_model=list[CycleOut])
def load_demo_data():
    """Load a realistic sample PCOS cycle history relative to today."""
    return seed_demo_cycles()


@app.get("/api/prediction", response_model=PredictionResponse)
def get_saved_prediction(
    current_stress: float | None = Query(default=None, ge=1.0, le=10.0),
    current_sleep: float | None = Query(default=None, ge=1.0, le=5.0),
    current_meds: int | None = Query(default=None, ge=0, le=1),
    ovulation_date: str | None = Query(default=None),
    as_of_date: str | None = Query(default=None),
):
    """Predict the next period date using the stored period history."""
    records = list_cycles()
    if not records:
        raise HTTPException(
            status_code=400,
            detail="No period dates logged yet. Add at least 1 period start date first.",
        )

    latest = records[-1]
    start_dates = [r["start_date"] for r in records]
    durations = [int(r.get("period_duration_days") or 5) for r in records]
    stresses = [float(r["stress_level"]) for r in records[:-1]]
    sleeps = [float(r["sleep_quality"]) for r in records[:-1]]
    meds = [int(r["medication_taken"]) for r in records[:-1]]

    eff_stress = current_stress if current_stress is not None else float(latest["stress_level"])
    eff_sleep = current_sleep if current_sleep is not None else float(latest["sleep_quality"])
    eff_meds = current_meds if current_meds is not None else int(latest["medication_taken"])
    eff_ovulation = ovulation_date if ovulation_date not in (None, "") else latest.get("ovulation_date")

    try:
        return predict_next_period(
            start_dates=start_dates,
            period_durations=durations,
            stress_levels=stresses or None,
            sleep_qualities=sleeps or None,
            medications=meds or None,
            current_stress=eff_stress,
            current_sleep=eff_sleep,
            current_meds=eff_meds,
            ovulation_date=eff_ovulation,
            as_of_date=as_of_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/predict", response_model=PredictionResponse)
def predict_stateless(payload: StatelessPredictRequest):
    """Stateless prediction endpoint accepting raw period start dates and optional triggers."""
    try:
        return predict_next_period(
            start_dates=payload.start_dates,
            period_durations=payload.period_durations,
            default_period_duration=payload.default_period_duration,
            stress_levels=payload.stress_levels,
            sleep_qualities=payload.sleep_qualities,
            medications=payload.medications,
            current_stress=payload.current_stress,
            current_sleep=payload.current_sleep,
            current_meds=payload.current_meds,
            ovulation_date=payload.ovulation_date,
            as_of_date=payload.as_of_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/clinical-summary")
def get_clinical_summary():
    """Return a doctor-visit clinical summary computed from logged cycles."""
    records = list_cycles()
    try:
        return build_clinical_summary(records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/clinical-summary/export")
def export_clinical_csv():
    """Download logged cycle history and derived lengths as a doctor-ready CSV."""
    records = list_cycles()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "start_date",
            "period_duration_days",
            "cycle_status",
            "cycle_length_days",
            "stress_level_1_to_10",
            "sleep_quality_1_to_5",
            "medication_taken",
            "ovulation_date",
            "symptoms",
            "notes",
        ]
    )
    for row in records:
        writer.writerow(
            [
                row["start_date"],
                row["period_duration_days"],
                row["cycle_status"],
                row["cycle_length"] if row["cycle_length"] is not None else "ongoing",
                row["stress_level"],
                row["sleep_quality"],
                "Yes" if row["medication_taken"] else "No",
                row["ovulation_date"] or "",
                row["symptoms"],
                row["notes"],
            ]
        )

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pcos_clinical_cycle_report.csv"},
    )
