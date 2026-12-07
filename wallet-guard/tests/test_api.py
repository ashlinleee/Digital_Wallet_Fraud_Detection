import json
import re
from pathlib import Path

import numpy as np
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

import api.main as main
from api.features import build_matrix
from api.model import apply_calibration
from api.schemas import PredictionResponse

client = TestClient(main.app)
ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "normal": {"type": "CASH_OUT", "step": 100, "amount": 2000, "oldbalanceOrg": 20000,
               "newbalanceOrig": 18000, "oldbalanceDest": 5000, "newbalanceDest": 7000},
    "drain": {"type": "TRANSFER", "step": 100, "amount": 50000, "oldbalanceOrg": 50000,
              "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0},
    "never_arrives": {"type": "TRANSFER", "step": 100, "amount": 20000, "oldbalanceOrg": 30000,
                      "newbalanceOrig": 10000, "oldbalanceDest": 5000, "newbalanceDest": 5000},
    "full_balance_ok": {"type": "TRANSFER", "step": 100, "amount": 50000, "oldbalanceOrg": 50000,
                        "newbalanceOrig": 0, "oldbalanceDest": 10000, "newbalanceDest": 60000},
}


def test_health_and_model_info():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"post_transaction", "pre_transaction"}
    info = client.get("/api/model").json()
    for mode in ("post_transaction", "pre_transaction"):
        assert 0 <= info[mode]["thresholds"]["verify"] <= info[mode]["thresholds"]["hold"] <= 1
        assert info[mode]["version"]


def test_openapi_docs_available():
    assert client.get("/api/docs").status_code == 200
    spec = client.get("/api/openapi.json").json()
    assert "/api/predict" in spec["paths"]


def test_prediction_contains_required_fields_and_request_id():
    response = client.post("/api/predict", json=PRESETS["normal"],
                           headers={"X-Request-ID": "demo-123"})
    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "demo-123" == response.headers["X-Request-ID"]
    for key in ("model_version", "scoring_mode", "ml_risk_score", "decision",
                "financial_consistency", "triggered_rules", "explanations",
                "engineered_features", "recommended_action", "latency"):
        assert key in body
    assert body["simulated_time"] == {"step": 100, "day": 4, "hour": 4}
    assert body["latency"]["model_inference_ms"] > 0


def test_normal_preset_is_approved():
    body = client.post("/api/predict", json=PRESETS["normal"]).json()
    assert body["financial_consistency"]["status"] == "PASSED"
    assert body["decision"] == "APPROVE" and not body["conditional"]


def test_money_never_arrives_is_not_unconditionally_approved():
    body = client.post("/api/predict", json=PRESETS["never_arrives"]).json()
    assert body["decision"] in {"REVIEW", "HOLD"}
    assert body["financial_consistency"]["status"] == "FAILED"
    assert body["financial_consistency"]["receiver"]["expected"] == 25000
    assert body["financial_consistency"]["receiver"]["difference"] == 20000
    assert any(r["code"] == "RECEIVER_NOT_CREDITED" for r in body["triggered_rules"])


def test_ml_score_is_unchanged_by_rules():
    """The API's ML score equals scoring the saved model directly."""
    tx = PRESETS["never_arrives"]
    body = client.post("/api/predict", json=tx).json()
    meta = json.loads((ROOT / "models/post_transaction/metadata.json").read_text())
    booster = xgb.Booster()
    booster.load_model(str(ROOT / "models/post_transaction/model.json"))
    raw = booster.predict(xgb.DMatrix(build_matrix(tx, meta["feature_names"]),
                                      feature_names=meta["feature_names"]))
    assert body["ml_raw_score"] == pytest.approx(float(raw[0]), abs=1e-7)
    assert body["ml_risk_score"] == pytest.approx(
        float(apply_calibration(raw, meta["calibration"])[0]), abs=1e-7)


def test_drain_and_full_balance_presets_are_escalated():
    drain = client.post("/api/predict", json=PRESETS["drain"]).json()
    assert drain["decision"] in {"REVIEW", "HOLD"}
    full = client.post("/api/predict", json=PRESETS["full_balance_ok"]).json()
    assert full["financial_consistency"]["status"] == "PASSED"
    assert full["decision"] in {"VERIFY", "REVIEW", "HOLD"}


def test_pre_transaction_mode_ignores_after_balances():
    tx = {**PRESETS["never_arrives"], "mode": "pre_transaction"}
    body = client.post("/api/predict", json=tx).json()
    assert body["scoring_mode"] == "pre_transaction"
    assert body["financial_consistency"]["status"] == "NOT_APPLICABLE"
    assert "newbalanceOrig" not in body["engineered_features"]


def test_missing_after_balance_falls_back_to_pre_model():
    tx = {k: v for k, v in PRESETS["normal"].items() if k != "newbalanceDest"}
    body = client.post("/api/predict", json=tx).json()
    assert body["requested_mode"] == "post_transaction"
    assert body["scoring_mode"] == "pre_transaction"
    assert body["financial_consistency"]["status"] == "UNVERIFIABLE"
    assert body["decision"] == "REVIEW"


def test_legacy_predict_path_still_works():
    assert client.post("/predict", json=PRESETS["normal"]).status_code == 200


def test_cors_is_restricted():
    allowed = client.options("/api/predict", headers={
        "Origin": "https://digital-wallet-fraud-detection.vercel.app",
        "Access-Control-Request-Method": "POST"})
    assert allowed.headers.get("access-control-allow-origin") == \
        "https://digital-wallet-fraud-detection.vercel.app"
    denied = client.options("/api/predict", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in denied.headers


def test_model_loading_failure_returns_structured_503(monkeypatch):
    monkeypatch.setattr(main, "MODELS", {})
    health = client.get("/api/health")
    assert health.status_code == 503 and health.json()["error"] == "model_unavailable"
    response = client.post("/api/predict", json=PRESETS["normal"])
    assert response.status_code == 503
    assert response.json()["decision"] == "ERROR"


def test_model_bundle_rejects_corrupt_artifacts(tmp_path):
    from api.model import ModelBundle
    (tmp_path / "metadata.json").write_text("{not json")
    with pytest.raises(Exception):
        ModelBundle(tmp_path)


def test_dashboard_is_served_and_uses_response_fields():
    page = client.get("/dashboard/")
    assert page.status_code == 200 and "Score a transaction" in page.text
    script = (ROOT / "public" / "app.js").read_text()
    assert "/api/predict" in script
    used = set(re.findall(r"\bd\.([a-z_]+)", script))
    assert used <= set(PredictionResponse.model_fields) | {"fields", "message", "request_id"}
