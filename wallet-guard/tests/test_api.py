from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
PAYLOAD = {
    "type": "TRANSFER",
    "amount": 5000,
    "oldbalanceOrg": 10000,
    "newbalanceOrig": 5000,
    "oldbalanceDest": 2000,
    "newbalanceDest": 7000,
    "step": 25,
}


def test_root_and_health_endpoints():
    assert client.get("/").status_code == 200
    dashboard = client.get("/dashboard/")
    assert dashboard.status_code == 200
    assert "Model comparison" in dashboard.text
    assert "XGBoost feature importance" in dashboard.text
    assert "Permutation importance" not in dashboard.text
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_prediction_response_contains_score_and_action():
    response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["prediction"] in (0, 1)
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["engineered_features"]["hour"] == 1
