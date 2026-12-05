# PCOS Next-Period Date Predictor

An adaptive **FastAPI + SQLite + Quantile ML** web application and API built to help individuals with **Polycystic Ovary Syndrome (PCOS)** log period start dates, predict their next expected period date and confidence window, and export doctor-ready clinical summaries.

> **Disclaimer:** Decision-support and cycle tracking tool only — not a substitute for professional medical diagnosis, treatment, or contraception advice.

---

## Why PCOS Cycle Prediction Is Hard (and How This Solves It)

With PCOS, irregular or delayed ovulation causes cycle lengths to swing widely (e.g., 30 to 90+ days). Standard period trackers that rely on simple 28-day averages or raw 3-cycle means frequently break down.

This system addresses that with:
1. **Calendar Date In → Calendar Date Out:** Users only have to log **period start dates** (e.g., `2026-11-30`)—works even with just 1–2 logged dates (cold-start clinical priors) and scales up to multi-year histories.
2. **Quantile Uncertainty Windows (`p10` / `p50` / `p90`):** Instead of a misleading exact-day guess, three **Quantile XGBoost** models (`reg:quantileerror`) predict an expected date **plus** an 80% confidence window (`window_start` to `window_end`).
3. **Optional High-Signal Triggers:** Logging stress (`1–10`), sleep quality (`1–5`), cycle-regulating medication (e.g., Metformin/Inositol), or an **ovulation/LH-surge date** dynamically refines the forecast. Logging ovulation locks in the ~11–16 day luteal phase and sharply narrows the predicted window.
4. **Mid-Cycle Conditional Re-Forecasting:** If today passes your initial median without bleeding, the predictor re-forecasts forward from the current cycle day instead of showing a stale past date.
5. **Doctor-Visit Clinical Summary & CSV Export:** Summarizes median/min/max/variability, prolonged cycles (`>45` days), high-variability flags, and stress/medication comparisons.

---

## Leak-Free Benchmark Results

Evaluated strictly by **`patient_id`** using `GroupShuffleSplit` (`260` train / `60` validation / `80` unseen held-out test patients; `1,840` test sequences; early stopping on validation only):

| Metric | Naive 3-Cycle Mean Baseline | Quantile XGBoost (`p50`) |
|---|---:|---:|
| **MAE (days)** | 9.34 | **8.22** (-1.12d) |
| **RMSE (days)** | 12.70 | **11.95** |
| **Within ±7 Days** | 52.6% | **60.1%** (+7.5%) |
| **80% Interval Coverage (`p10`–`p90`)** | — | **78.3%** |

*(Metrics are saved automatically to `model_metrics.json` by `model_training.py`.)*

---

## Project Structure

```
app.py                  ← FastAPI REST API + dashboard server
database.py             ← SQLite persistence (cycles & derived lengths)
schemas.py              ← Pydantic v2 request/response validation
features.py             ← Shared date validation & 22-feature extraction (train/serve parity)
predictor.py            ← Hybrid quantile ML + cold-start + ovulation lock + mid-cycle re-forecast
clinical_summary        ← Built into predictor.py & /api/clinical-summary
generate_data.py        ← Reproducible physiological PCOS cycle simulator (seed=42)
model_training.py       ← Patient-grouped leak-free training & baseline benchmark
predict.py              ← CLI prediction tool
static/index.html       ← Interactive web dashboard + SVG cycle/uncertainty chart
tests/
  test_training.py      ← Feature, zero-leakage split & benchmark tests
  test_predictor.py     ← Date math, cold-start, ovulation lock & mid-cycle tests
  test_api.py           ← FastAPI TestClient CRUD, prediction & CSV export tests
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Web Dashboard & API
```bash
uvicorn app:app --reload
```
- Dashboard: `http://127.0.0.1:8000/`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

### 3. CLI Prediction Example
```bash
python predict.py --dates 2026-08-08 2026-09-21 2026-10-29 2026-11-30 --stress 6 --sleep 3 --meds 1
```

### 4. Re-generate Data, Re-train & Run Tests
```bash
python generate_data.py
python model_training.py
pytest tests/ -v
```
