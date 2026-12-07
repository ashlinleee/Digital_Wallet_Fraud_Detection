from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from api.config import MAX_MONEY, MAX_STEP, MIN_STEP

def Money(**kwargs):
    return Field(ge=0, le=MAX_MONEY, allow_inf_nan=False, strict=True, **kwargs)


class Transaction(BaseModel):
    """A PaySim-style TRANSFER or CASH_OUT.

    Suspicious-but-valid records (e.g. balances that do not reconcile) are
    accepted and analysed; only malformed input is rejected (decision INVALID).
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "type": "TRANSFER", "step": 100, "amount": 20000,
                "oldbalanceOrg": 30000, "newbalanceOrig": 10000,
                "oldbalanceDest": 5000, "newbalanceDest": 5000,
                "mode": "post_transaction", "settlement_status": "COMPLETED",
            }
        },
    )

    type: Literal["TRANSFER", "CASH_OUT"]
    step: int = Field(
        ge=MIN_STEP, le=MAX_STEP, strict=True,
        description="PaySim simulated hour index (1–743). day = step // 24, hour = step % 24.",
    )
    amount: float = Field(gt=0, le=MAX_MONEY, allow_inf_nan=False, strict=True)
    oldbalanceOrg: float = Money(description="Sender balance before the transaction.")
    oldbalanceDest: float = Money(description="Receiver balance before the transaction.")
    newbalanceOrig: Optional[float] = Field(
        default=None, ge=0, le=MAX_MONEY, allow_inf_nan=False, strict=True,
        description="Sender balance after the transaction. Omit if unknown.")
    newbalanceDest: Optional[float] = Field(
        default=None, ge=0, le=MAX_MONEY, allow_inf_nan=False, strict=True,
        description="Receiver balance after the transaction. Omit if unknown.")
    mode: Literal["post_transaction", "pre_transaction"] = "post_transaction"
    settlement_status: Literal["COMPLETED", "PENDING"] = Field(
        default="COMPLETED",
        description="PENDING if the receiver credit may still be in flight.")
    transaction_id: Optional[str] = Field(default=None, max_length=64,
                                          pattern=r"^[A-Za-z0-9_\-]+$")


class BalanceCheck(BaseModel):
    expected: Optional[float]
    actual: Optional[float]
    difference: Optional[float] = Field(description="expected − actual")


class FinancialConsistency(BaseModel):
    status: Literal["PASSED", "EXPLAINED", "FAILED", "PENDING", "UNVERIFIABLE", "NOT_APPLICABLE"]
    sender: BalanceCheck
    receiver: BalanceCheck


class TriggeredRule(BaseModel):
    code: str
    decision: str
    category: str
    message: str
    details: dict[str, Any]
    condition: Optional[str] = None


class Contribution(BaseModel):
    feature: str
    value: float
    contribution_log_odds: float
    direction: str
    available: str


class Explanations(BaseModel):
    ml: list[Contribution] = Field(description="Top XGBoost TreeSHAP contributions (log-odds).")
    rules: list[str]
    decision: list[str]


class Latency(BaseModel):
    model_inference_ms: float
    server_processing_ms: float


class SimulatedTime(BaseModel):
    step: int
    day: int
    hour: int


class PredictionResponse(BaseModel):
    request_id: str
    transaction_id: Optional[str]
    model_version: str
    requested_mode: str
    scoring_mode: str
    ml_risk_score: float = Field(description="Calibrated XGBoost risk score in [0, 1].")
    ml_raw_score: float
    ml_score_note: str
    ml_decision: Literal["APPROVE", "VERIFY", "HOLD"]
    decision: Literal["APPROVE", "VERIFY", "REVIEW", "HOLD"]
    conditional: bool
    conditions: list[str]
    decided_by: str
    thresholds: dict[str, float]
    financial_consistency: FinancialConsistency
    triggered_rules: list[TriggeredRule]
    explanations: Explanations
    recommended_action: str
    engineered_features: dict[str, float]
    simulated_time: SimulatedTime
    latency: Latency


class ErrorField(BaseModel):
    field: str
    message: str
    type: str


class ErrorResponse(BaseModel):
    request_id: str
    decision: Literal["INVALID", "ERROR"]
    error: str
    message: str
    fields: list[ErrorField] = []
