"""
Pydantic v2 Request & Response Schemas for the PCOS Predictor API.
"""

from datetime import date
from pydantic import BaseModel, Field, field_validator


def _validate_iso_date(value: str | None) -> str | None:
    if value is None:
        return None
    date.fromisoformat(value.strip())
    return value.strip()


class CycleCreate(BaseModel):
    """Payload to log a period start date with optional cycle triggers."""

    start_date: str = Field(..., description="Period start date in YYYY-MM-DD format")
    period_duration_days: int = Field(
        default=5,
        ge=1,
        le=14,
        description="Bleeding duration in days (normal period lasts 3-7 days; default 5)",
    )
    stress_level: int = Field(default=5, ge=1, le=10)
    sleep_quality: int = Field(default=3, ge=1, le=5)
    medication_taken: int = Field(default=0, ge=0, le=1)
    ovulation_date: str | None = Field(default=None, description="Optional ovulation/LH surge date (YYYY-MM-DD)")
    symptoms: str = Field(default="", max_length=240)
    notes: str = Field(default="", max_length=500)

    @field_validator("start_date")
    @classmethod
    def check_start_date(cls, value: str) -> str:
        return _validate_iso_date(value)  # type: ignore[return-value]

    @field_validator("ovulation_date")
    @classmethod
    def check_ovulation_date(cls, value: str | None) -> str | None:
        if value == "":
            return None
        return _validate_iso_date(value)


class CycleOut(BaseModel):
    """Stored period entry returned by API."""

    id: int
    start_date: str
    period_duration_days: int
    period_end_date: str
    stress_level: int
    sleep_quality: int
    medication_taken: int
    ovulation_date: str | None = None
    symptoms: str
    notes: str
    created_at: str
    cycle_length: int | None = None
    cycle_status: str


class StatelessPredictRequest(BaseModel):
    """Stateless prediction request using user-supplied dates and optional triggers."""

    start_dates: list[str] = Field(..., min_length=1, description="List of period start dates (YYYY-MM-DD)")
    period_durations: list[int] | None = None
    default_period_duration: int = Field(default=5, ge=1, le=14)
    stress_levels: list[float] | None = None
    sleep_qualities: list[float] | None = None
    medications: list[int] | None = None
    current_stress: float = Field(default=5.0, ge=1.0, le=10.0)
    current_sleep: float = Field(default=3.0, ge=1.0, le=5.0)
    current_meds: int = Field(default=0, ge=0, le=1)
    ovulation_date: str | None = None
    as_of_date: str | None = None

    @field_validator("start_dates")
    @classmethod
    def check_dates(cls, values: list[str]) -> list[str]:
        return [_validate_iso_date(v) for v in values]  # type: ignore[misc]

    @field_validator("ovulation_date", "as_of_date")
    @classmethod
    def check_optional_dates(cls, value: str | None) -> str | None:
        if value == "":
            return None
        return _validate_iso_date(value)


class PredictionResponse(BaseModel):
    """Predicted next period date, bleeding span, confidence window, and explanation."""

    last_period_date: str
    as_of_date: str
    current_cycle_day: int
    cycle_status: str
    is_currently_on_period: bool
    current_period_day: int | None = None
    current_period_end_date: str
    expected_period_duration_days: int
    completed_cycles_count: int
    predicted_cycle_length: int
    window_min_days: int
    window_max_days: int
    expected_date: str
    expected_end_date: str
    window_start: str
    window_end: str
    uncertainty_plus_minus_days: float
    confidence_tier: str
    irregularity_index: float
    ovulation_locked: bool
    is_delayed_re_forecast: bool
    factors_applied: list[str]
