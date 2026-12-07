import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.predictor import PROJECT_ROOT, load_artifacts, predict_transaction
from api.schemas import PredictionResponse, Transaction

app = FastAPI(
    title="WalletGuard Fraud Detection API",
    version="1.0.0",
    description="Scores TRANSFER and CASH_OUT transactions for fraud risk.",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error_response(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    details = [
        {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.middleware("http")
async def report_processing_time(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - started) * 1000:.3f}"
    return response


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "WalletGuard", "docs": "/api/docs"}


@app.get("/health")
@app.get("/api/health", include_in_schema=False)
def health() -> dict[str, str]:
    load_artifacts()
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
@app.post("/api/predict", response_model=PredictionResponse, include_in_schema=False)
def predict(transaction: Transaction) -> PredictionResponse:
    started = time.perf_counter()
    probability, features = predict_transaction(transaction.model_dump())
    _, _, thresholds = load_artifacts()
    review_threshold = thresholds.get("review", 0.5)
    hold_threshold = thresholds["hold"]

    if probability >= hold_threshold:
        prediction, risk, action = (
            1,
            "HIGH",
            "Pause this transaction only; request step-up verification and human review. Do not freeze the wallet.",
        )
    elif probability >= review_threshold:
        prediction, risk, action = (
            1,
            "MEDIUM",
            "Allow with a short delay, notify the customer, and queue for human review.",
        )
    else:
        prediction, risk, action = 0, "LOW", "Process normally."
    decision = {"LOW": "APPROVE", "MEDIUM": "REVIEW", "HIGH": "HOLD"}[risk]

    return PredictionResponse(
        fraud_probability=probability,
        prediction=prediction,
        risk_level=risk,
        recommended_action=action,
        engineered_features=features,
        decision=decision,
        action=action,
        model_latency_ms=(time.perf_counter() - started) * 1000,
    )


# On Vercel, public/ is served by the CDN and is not bundled with the function.
if (PROJECT_ROOT / "public").is_dir():
    app.mount(
        "/dashboard",
        StaticFiles(directory=PROJECT_ROOT / "public", html=True),
        name="dashboard",
    )
