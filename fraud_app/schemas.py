"""Request and response shapes for the API (checked automatically by pydantic).

Why: FastAPI uses these classes to reject malformed requests with a clear 422
error before any of our code runs, and to build the interactive docs page
(/docs) with example fields. Money fields reject negatives and NaN/inf here;
the deeper checks (known transaction types, etc.) happen in validation.py,
which is shared with the Streamlit demo.

`protected_namespaces=()` silences a pydantic warning about field names that
start with "model_" (we have a `model_name` field).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud_app import config

ModelName = Literal["robust", "simple"]


class TransactionIn(BaseModel):
    """One transaction, with the same fields as the PaySim data."""

    model_config = ConfigDict(extra="ignore", json_schema_extra={
        "example": {
            "step": 12,
            "type": "TRANSFER",
            "amount": 181.0,
            "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        }
    })

    step: int = Field(ge=1, description="Hour number (1 = first hour). Only the hour of day matters to the model.")
    type: str = Field(description="PAYMENT, TRANSFER, CASH_OUT, DEBIT or CASH_IN")
    amount: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceOrg: float = Field(ge=0, allow_inf_nan=False, description="Sender's balance before")
    newbalanceOrig: float = Field(ge=0, allow_inf_nan=False, description="Sender's balance after")
    oldbalanceDest: float = Field(ge=0, allow_inf_nan=False, description="Receiver's balance before")
    newbalanceDest: float = Field(ge=0, allow_inf_nan=False, description="Receiver's balance after")


class _ScoringOptions(BaseModel):
    model: ModelName = Field(default=config.DEFAULT_MODEL, description="Which model scores the transaction")
    sensitivity: str | None = Field(
        default=None, description="Name of an alert-sensitivity preset (robust model only); see GET /presets"
    )
    threshold: float | None = Field(
        default=None, ge=0, le=1, description="Custom alert threshold between 0 and 1 (instead of a preset)"
    )


class PredictRequest(_ScoringOptions):
    transaction: TransactionIn


class BatchRequest(_ScoringOptions):
    transactions: list[TransactionIn] = Field(min_length=1, max_length=config.MAX_BATCH_SIZE)


class ReasonOut(BaseModel):
    feature: str
    label: str
    value: float
    contribution: float = Field(description="How strongly this feature pushed the score toward fraud")


class PredictionOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    scored_by_model: bool = Field(description="False for transaction types the model does not cover")
    score: float = Field(description="0-1 ranking score; higher = more fraud-like (not a literal probability)")
    threshold: float
    is_alert: bool
    reasons: list[ReasonOut]
    note: str | None = None
    sensitivity: str | None = Field(default=None, description="Preset used, if any")


class BatchOut(BaseModel):
    count: int
    alerts: int
    results: list[PredictionOut]


class HealthOut(BaseModel):
    status: str
    models_loaded: list[str]
    default_model: str


class ModelInfoOut(BaseModel):
    name: str
    default_threshold: float
    n_features: int
    test_metrics: dict[str, float | None]
    versions: dict[str, str]


class PresetOut(BaseModel):
    review_cost: float
    threshold: float
    alerts_per_100k_transactions: float
    precision: float
    recall: float


class PresetsOut(BaseModel):
    default: str
    computed_on: str = "validation set, robust model"
    presets: dict[str, PresetOut]