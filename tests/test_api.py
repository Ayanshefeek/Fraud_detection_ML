"""Tests for the HTTP API, using FastAPI's in-process test client.

No real server or model files are needed: the app is built around the
stand-in service from conftest. `with TestClient(app)` runs the startup
code, as a real server would.
"""

import pytest
from fastapi.testclient import TestClient

from fraud_app import config
from fraud_app.api import create_app


@pytest.fixture
def client(service):
    with TestClient(create_app(service=service)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "models_loaded": ["robust", "simple"], "default_model": "robust"}


def test_models_lists_both_models(client):
    body = client.get("/models").json()
    assert [m["name"] for m in body] == ["robust", "simple"]
    assert body[0]["n_features"] == 13


def test_presets(client):
    body = client.get("/presets").json()
    assert body["default"] == "Balanced (default)"
    assert body["presets"]["Strict"]["threshold"] == 0.99


def test_predict_fraud_like_transaction(client, fraud_tx):
    r = client.post("/predict", json={"transaction": fraud_tx})
    assert r.status_code == 200
    body = r.json()
    assert body["is_alert"] is True
    assert body["score"] > 0.9
    assert 1 <= len(body["reasons"]) <= 3


def test_predict_normal_transaction(client, normal_tx):
    body = client.post("/predict", json={"transaction": normal_tx}).json()
    assert body["is_alert"] is False and body["reasons"] == []


def test_predict_with_sensitivity_preset(client, fraud_tx):
    body = client.post("/predict", json={"transaction": fraud_tx, "sensitivity": "Strict"}).json()
    assert body["threshold"] == 0.99 and body["sensitivity"] == "Strict"


def test_predict_with_custom_threshold(client, fraud_tx):
    body = client.post("/predict", json={"transaction": fraud_tx, "threshold": 0.3, "model": "simple"}).json()
    assert body["threshold"] == 0.3 and body["model_name"] == "simple"


def test_sensitivity_and_threshold_together_is_422(client, fraud_tx):
    r = client.post("/predict", json={"transaction": fraud_tx, "sensitivity": "Strict", "threshold": 0.3})
    assert r.status_code == 422 and "not both" in r.json()["detail"]


def test_unknown_sensitivity_is_422(client, fraud_tx):
    r = client.post("/predict", json={"transaction": fraud_tx, "sensitivity": "Nope"})
    assert r.status_code == 422 and "Unknown sensitivity" in r.json()["detail"]


def test_unknown_model_is_422(client, fraud_tx):
    r = client.post("/predict", json={"transaction": fraud_tx, "model": "magic"})
    assert r.status_code == 422


def test_unknown_transaction_type_is_422(client, fraud_tx):
    r = client.post("/predict", json={"transaction": {**fraud_tx, "type": "BITCOIN"}})
    assert r.status_code == 422 and "Unknown transaction type" in r.json()["detail"]


def test_negative_amount_is_422(client, fraud_tx):
    r = client.post("/predict", json={"transaction": {**fraud_tx, "amount": -5}})
    assert r.status_code == 422


def test_missing_field_is_422(client, fraud_tx):
    del fraud_tx["newbalanceDest"]
    r = client.post("/predict", json={"transaction": fraud_tx})
    assert r.status_code == 422


def test_threshold_out_of_range_is_422(client, fraud_tx):
    r = client.post("/predict", json={"transaction": fraud_tx, "threshold": 1.5})
    assert r.status_code == 422


def test_type_outside_the_model_is_scored_as_no_alert(client, normal_tx):
    body = client.post("/predict", json={"transaction": {**normal_tx, "type": "PAYMENT"}}).json()
    assert body["scored_by_model"] is False and body["is_alert"] is False
    assert "not scored by the model" in body["note"]


def test_batch(client, fraud_tx, normal_tx):
    body = client.post("/predict/batch", json={"transactions": [fraud_tx, normal_tx]}).json()
    assert body["count"] == 2 and body["alerts"] == 1
    assert [r["is_alert"] for r in body["results"]] == [True, False]


def test_batch_rejects_empty_and_oversized(client, fraud_tx):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    too_many = [fraud_tx] * (config.MAX_BATCH_SIZE + 1)
    assert client.post("/predict/batch", json={"transactions": too_many}).status_code == 422


def test_docs_page_is_served(client):
    assert client.get("/docs").status_code == 200
    assert "/predict" in client.get("/openapi.json").json()["paths"]