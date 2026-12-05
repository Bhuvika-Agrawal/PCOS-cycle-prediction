"""
FastAPI Integration Tests using TestClient and isolated temporary SQLite DB.
"""

from datetime import date, timedelta
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from app import app


@pytest.fixture()
def client(monkeypatch, tmp_path: Path):
    """Create a TestClient backed by an isolated SQLite database."""
    db_file = tmp_path / "test_pcos.db"
    monkeypatch.setenv("PCOS_DB_PATH", str(db_file))
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_dashboard_serve(client: TestClient):
    """Verify / and /api/health respond properly."""
    dash = client.get("/")
    assert dash.status_code == 200
    assert "PCOS Next-Period Date Predictor" in dash.text
    assert "5 days (Default)" in dash.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


def test_cycle_crud_prediction_and_clinical_export(client: TestClient):
    """Verify logging dates, current/past classification, prediction, summary, and delete."""
    empty_pred = client.get("/api/prediction")
    assert empty_pred.status_code == 400

    today = date.today()
    d1 = (today - timedelta(days=83)).isoformat()
    d2 = (today - timedelta(days=41)).isoformat()
    d3 = (today - timedelta(days=2)).isoformat()  # Day 3 of active 5-day period

    for payload in [
        {"start_date": d1, "period_duration_days": 5, "stress_level": 7, "sleep_quality": 2, "medication_taken": 0},
        {"start_date": d2, "period_duration_days": 5, "stress_level": 5, "sleep_quality": 3, "medication_taken": 1},
        {"start_date": d3, "period_duration_days": 5, "stress_level": 6, "sleep_quality": 3, "medication_taken": 1},
    ]:
        resp = client.post("/api/cycles", json=payload)
        assert resp.status_code == 201

    # Future date must be rejected
    future_date = (today + timedelta(days=3)).isoformat()
    bad_resp = client.post("/api/cycles", json={"start_date": future_date})
    assert bad_resp.status_code == 422

    cycles = client.get("/api/cycles").json()
    assert len(cycles) == 3
    assert cycles[0]["cycle_length"] == 42
    assert cycles[0]["cycle_status"] == "past"
    assert cycles[1]["cycle_length"] == 39
    assert cycles[1]["cycle_status"] == "past"
    assert cycles[2]["cycle_length"] is None
    assert cycles[2]["cycle_status"] == "current_period"

    pred = client.get("/api/prediction")
    assert pred.status_code == 200
    data = pred.json()
    assert data["last_period_date"] == d3
    assert data["is_currently_on_period"] is True
    assert data["current_period_day"] == 3
    assert data["expected_period_duration_days"] == 5
    assert data["expected_date"] > d3

    summary = client.get("/api/clinical-summary").json()
    assert summary["completed_cycles"] == 2
    assert summary["median_cycle_days"] == 40.5
    assert summary["median_bleeding_days"] == 5.0

    csv_resp = client.get("/api/clinical-summary/export")
    assert csv_resp.status_code == 200
    assert d3 in csv_resp.text

    del_resp = client.delete(f"/api/cycles/{cycles[0]['id']}")
    assert del_resp.status_code == 200
    assert len(client.get("/api/cycles").json()) == 2


def test_stateless_predict_and_demo_seed(client: TestClient):
    """Verify /api/predict and /api/demo-data endpoints."""
    today = date.today()
    d1 = (today - timedelta(days=50)).isoformat()
    d2 = (today - timedelta(days=5)).isoformat()
    stateless = client.post(
        "/api/predict",
        json={
            "start_dates": [d1, d2],
            "current_stress": 7,
            "current_sleep": 2,
            "current_meds": 0,
        },
    )
    assert stateless.status_code == 200
    assert stateless.json()["last_period_date"] == d2

    demo = client.post("/api/demo-data")
    assert demo.status_code == 200
    assert len(demo.json()) == 7
    assert demo.json()[-1]["cycle_status"] == "current_cycle"
