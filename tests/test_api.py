"""
FastAPI Integration Tests using TestClient and isolated temporary SQLite DB.
"""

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

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


def test_cycle_crud_prediction_and_clinical_export(client: TestClient):
    """Verify logging dates, live prediction, summary, CSV export, and delete."""
    # Empty state returns 400 for saved prediction
    empty_pred = client.get("/api/prediction")
    assert empty_pred.status_code == 400

    # Log 3 dates ending Nov 30, 2026
    for payload in [
        {"start_date": "2026-09-10", "stress_level": 7, "sleep_quality": 2, "medication_taken": 0},
        {"start_date": "2026-10-22", "stress_level": 5, "sleep_quality": 3, "medication_taken": 1},
        {"start_date": "2026-11-30", "stress_level": 6, "sleep_quality": 3, "medication_taken": 1},
    ]:
        resp = client.post("/api/cycles", json=payload)
        assert resp.status_code == 201

    cycles = client.get("/api/cycles").json()
    assert len(cycles) == 3
    assert cycles[0]["cycle_length"] == 42
    assert cycles[1]["cycle_length"] == 39
    assert cycles[2]["cycle_length"] is None

    pred = client.get("/api/prediction", params={"as_of_date": "2026-12-05"})
    assert pred.status_code == 200
    data = pred.json()
    assert data["last_period_date"] == "2026-11-30"
    assert data["expected_date"] > "2026-11-30"

    summary = client.get("/api/clinical-summary").json()
    assert summary["completed_cycles"] == 2
    assert summary["median_cycle_days"] == 40.5

    csv_resp = client.get("/api/clinical-summary/export")
    assert csv_resp.status_code == 200
    assert "2026-11-30" in csv_resp.text

    del_resp = client.delete(f"/api/cycles/{cycles[0]['id']}")
    assert del_resp.status_code == 200
    assert len(client.get("/api/cycles").json()) == 2


def test_stateless_predict_and_demo_seed(client: TestClient):
    """Verify /api/predict and /api/demo-data endpoints."""
    stateless = client.post(
        "/api/predict",
        json={
            "start_dates": ["2026-10-15", "2026-11-30"],
            "current_stress": 7,
            "current_sleep": 2,
            "current_meds": 0,
            "as_of_date": "2026-12-05",
        },
    )
    assert stateless.status_code == 200
    assert stateless.json()["last_period_date"] == "2026-11-30"

    demo = client.post("/api/demo-data")
    assert demo.status_code == 200
    assert len(demo.json()) == 7
    assert demo.json()[-1]["cycle_length"] is None
