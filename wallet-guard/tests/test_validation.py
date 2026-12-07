import json

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
BASE_PAYLOAD = {
    "type": "TRANSFER",
    "amount": 100,
    "oldbalanceOrg": 500,
    "newbalanceOrig": 400,
    "oldbalanceDest": 0,
    "newbalanceDest": 100,
}


def test_negative_amount_is_rejected():
    response = client.post("/predict", json={**BASE_PAYLOAD, "amount": -1})
    assert response.status_code == 422


def test_unsupported_transaction_type_is_rejected():
    response = client.post("/predict", json={**BASE_PAYLOAD, "type": "DEPOSIT"})
    assert response.status_code == 422


def test_missing_required_balance_is_rejected():
    payload = {key: value for key, value in BASE_PAYLOAD.items() if key != "newbalanceDest"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_non_finite_amount_is_rejected():
    response = client.post(
        "/predict",
        content=json.dumps({**BASE_PAYLOAD, "amount": float("inf")}),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
