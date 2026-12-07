from typing import Literal

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    type: Literal["TRANSFER", "CASH_OUT"]
    amount: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceOrg: float = Field(ge=0, allow_inf_nan=False)
    newbalanceOrig: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceDest: float = Field(ge=0, allow_inf_nan=False)
    newbalanceDest: float = Field(ge=0, allow_inf_nan=False)
    step: int = Field(default=1, ge=0)


class PredictionResponse(BaseModel):
    fraud_probability: float
    prediction: int
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_action: str
    engineered_features: dict[str, float]
    decision: Literal["APPROVE", "REVIEW", "HOLD"]
    action: str
    model_latency_ms: float
