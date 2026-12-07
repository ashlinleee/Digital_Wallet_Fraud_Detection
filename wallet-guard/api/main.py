"""WalletGuard FastAPI application (MLB-CO4).

Layers, kept independent:
  1. Input validation (Pydantic)       → INVALID on malformed input
  2. ML risk score (XGBoost, calibrated) → APPROVE / VERIFY / HOLD band
  3. Financial-consistency rules       → may escalate to VERIFY / REVIEW / HOLD
The final decision is the most severe of 2 and 3; the ML score is never altered.
"""

from __future__ import annotations

import logging
import re
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.config import ALLOWED_ORIGINS, PROJECT_ROOT
from api.model import load_models
from api.rules import check_consistency, decide
from api.schemas import ErrorResponse, PredictionResponse, Transaction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("walletguard")

app = FastAPI(
    title="WalletGuard Fraud Detection API",
    version="2.0.0",
    description=(
        "Hybrid fraud screening for PaySim TRANSFER and CASH_OUT transactions: "
        "input validation, a calibrated XGBoost risk score and independent "
        "financial-consistency rules. Trained on synthetic PaySim data; "
        "not connected to any real payment system."
    ),
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID", "X-Process-Time-ms"],
)

# Load models once per process (cold start), not per request.
MODEL_ERROR: str | None = None
try:
    MODELS = load_models()
except Exception as exc:  # pragma: no cover - exercised via monkeypatch in tests
    MODELS = {}
    MODEL_ERROR = f"{type(exc).__name__}: {exc}"
    log.error("model loading failed: %s", MODEL_ERROR)

_REQUEST_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def _error(request: Request, status: int, decision: str, error: str,
           message: str, fields: list | None = None) -> JSONResponse:
    body = ErrorResponse(request_id=_request_id(request), decision=decision,
                         error=error, message=message, fields=fields or [])
    return JSONResponse(status_code=status, content=body.model_dump())


@app.middleware("http")
async def request_context(request: Request, call_next):
    incoming = request.headers.get("X-Request-ID", "")
    request.state.request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed:.3f}"
    log.info("request_id=%s %s %s status=%s %.2fms", request.state.request_id,
             request.method, request.url.path, response.status_code, elapsed)
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    fields = []
    for item in exc.errors():
        loc = [str(p) for p in item["loc"] if p != "body"]
        fields.append({"field": ".".join(loc) or "body", "message": item["msg"],
                       "type": item["type"]})
    return _error(request, 422, "INVALID", "validation_error",
                  "The transaction is malformed and was not scored.", fields)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    log.exception("request_id=%s unhandled error", _request_id(request))
    return _error(request, 500, "ERROR", "internal_error",
                  "Unexpected server error. Retry, and report the request ID if it persists.")


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "WalletGuard", "docs": "/api/docs", "dashboard": "/"}


@app.get("/api/health", tags=["service"])
@app.get("/health", include_in_schema=False)
def health(request: Request):
    if MODEL_ERROR or not MODELS:
        return _error(request, 503, "ERROR", "model_unavailable",
                      "Model artifacts could not be loaded.")
    return {"status": "ok", "models": {m: b.version for m, b in MODELS.items()}}


@app.get("/api/model", tags=["service"])
@app.get("/model", include_in_schema=False)
def model_info(request: Request):
    if not MODELS:
        return _error(request, 503, "ERROR", "model_unavailable",
                      "Model artifacts could not be loaded.")
    return {mode: bundle.info() for mode, bundle in MODELS.items()}


@app.post(
    "/api/predict",
    response_model=PredictionResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["scoring"],
)
@app.post("/predict", response_model=PredictionResponse, include_in_schema=False)
def predict(transaction: Transaction, request: Request):
    started = time.perf_counter()
    if not MODELS:
        return _error(request, 503, "ERROR", "model_unavailable",
                      "Model artifacts could not be loaded; the transaction was not scored.")
    tx = transaction.model_dump()
    requested = tx["mode"]
    after_known = tx["newbalanceOrig"] is not None and tx["newbalanceDest"] is not None
    scoring_mode = requested if (requested == "pre_transaction" or after_known) else "pre_transaction"
    bundle = MODELS[scoring_mode]

    record = {k: v for k, v in tx.items() if v is not None}
    score = bundle.score(record)
    report = check_consistency(tx, requested)
    outcome = decide(score.risk_score, bundle.thresholds, report)

    log.info("request_id=%s mode=%s decision=%s ml=%s rules=%s", _request_id(request),
             scoring_mode, outcome["decision"], outcome["ml_decision"],
             ",".join(h.code for h in report.hits) or "-")
    step = tx["step"]
    return PredictionResponse(
        request_id=_request_id(request),
        transaction_id=tx.get("transaction_id"),
        model_version=bundle.version,
        requested_mode=requested,
        scoring_mode=scoring_mode,
        ml_risk_score=score.risk_score,
        ml_raw_score=score.raw_score,
        ml_score_note=(
            "Calibrated on PaySim validation data. Treat as a relative ML risk score, "
            "not a guaranteed real-world fraud probability."
        ),
        ml_decision=outcome["ml_decision"],
        decision=outcome["decision"],
        conditional=outcome["conditional"],
        conditions=outcome["conditions"],
        decided_by=outcome["decided_by"],
        thresholds={"verify": bundle.thresholds.verify, "hold": bundle.thresholds.hold},
        financial_consistency={
            "status": report.status,
            "sender": {"expected": report.sender_expected, "actual": report.sender_actual,
                       "difference": report.sender_difference},
            "receiver": {"expected": report.receiver_expected, "actual": report.receiver_actual,
                         "difference": report.receiver_difference},
        },
        triggered_rules=[h.as_dict() for h in report.hits],
        explanations={
            "ml": score.contributions,
            "rules": [f"{h.code}: {h.message}" for h in report.hits],
            "decision": outcome["reasons"],
        },
        recommended_action=outcome["recommended_action"],
        engineered_features=score.features,
        simulated_time={"step": step, "day": step // 24, "hour": step % 24},
        latency={"model_inference_ms": round(score.inference_ms, 3),
                 "server_processing_ms": round((time.perf_counter() - started) * 1000, 3)},
    )


# Local runs serve the dashboard too; on Vercel the CDN serves public/.
if (PROJECT_ROOT / "public").is_dir():
    app.mount("/dashboard", StaticFiles(directory=PROJECT_ROOT / "public", html=True),
              name="dashboard")
