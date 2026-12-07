import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
BASE = {"type": "TRANSFER", "step": 10, "amount": 100, "oldbalanceOrg": 500,
        "newbalanceOrig": 400, "oldbalanceDest": 0, "newbalanceDest": 100}


def invalid(payload=None, raw=None):
    if raw is not None:
        response = client.post("/api/predict", content=raw,
                               headers={"Content-Type": "application/json"})
    else:
        response = client.post("/api/predict", json=payload)
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["decision"] == "INVALID" and body["error"] == "validation_error"
    assert body["request_id"]
    return {f["field"] for f in body["fields"]}


@pytest.mark.parametrize("amount", [0, -1, -0.01])
def test_amount_must_be_positive(amount):
    assert "amount" in invalid({**BASE, "amount": amount})


@pytest.mark.parametrize("field", ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"])
def test_negative_balances_rejected(field):
    assert field in invalid({**BASE, field: -5})


@pytest.mark.parametrize("field", ["type", "step", "amount", "oldbalanceOrg", "oldbalanceDest"])
def test_required_fields(field):
    payload = {k: v for k, v in BASE.items() if k != field}
    assert field in invalid(payload)


@pytest.mark.parametrize("tx_type", ["DEPOSIT", "PAYMENT", "transfer", ""])
def test_unsupported_type(tx_type):
    assert "type" in invalid({**BASE, "type": tx_type})


@pytest.mark.parametrize("step", [0, 744, -3, 1.5, "10", None])
def test_invalid_steps(step):
    assert "step" in invalid({**BASE, "step": step})


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers(token):
    raw = '{"type":"TRANSFER","step":10,"amount":%s,"oldbalanceOrg":500,"oldbalanceDest":0}' % token
    assert "amount" in invalid(raw=raw)


def test_excessively_large_amount():
    assert "amount" in invalid({**BASE, "amount": 1e13})


def test_string_numbers_and_unknown_fields_rejected():
    assert "amount" in invalid({**BASE, "amount": "100"})
    assert "isFraud" in invalid({**BASE, "isFraud": 1})


def test_malformed_json():
    assert invalid(raw="{bad json")


def test_suspicious_but_valid_record_is_analysed_not_rejected():
    payload = {**BASE, "newbalanceOrig": 999999, "newbalanceDest": 0}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["financial_consistency"]["status"] == "FAILED"
