"""Tests for the service layer (rules between the API and the predictor)."""

import pytest

from fraud_app import config
from fraud_app.service import PredictionService, ServiceError
from fraud_app.validation import InvalidTransactionError


def test_predict_returns_prediction_fields_and_sensitivity(service, fraud_tx):
    result = service.predict(fraud_tx)
    assert result["is_alert"] and result["scored_by_model"]
    assert result["sensitivity"] is None
    assert result["threshold"] == 0.5          # the model's own default threshold


def test_sensitivity_preset_sets_the_threshold(service, fraud_tx):
    result = service.predict(fraud_tx, sensitivity="Strict")
    assert result["threshold"] == 0.99
    assert result["sensitivity"] == "Strict"


def test_sensitivity_and_threshold_together_rejected(service, fraud_tx):
    with pytest.raises(ServiceError, match="not both"):
        service.predict(fraud_tx, sensitivity="Strict", threshold=0.3)


def test_unknown_sensitivity_rejected(service, fraud_tx):
    with pytest.raises(ServiceError, match="Unknown sensitivity"):
        service.predict(fraud_tx, sensitivity="Whatever")


def test_sensitivity_only_for_robust_model(service, fraud_tx):
    with pytest.raises(ServiceError, match="robust"):
        service.predict(fraud_tx, model_name="simple", sensitivity="Strict")


def test_custom_threshold_works_for_any_model(service, fraud_tx):
    result = service.predict(fraud_tx, model_name="simple", threshold=0.2)
    assert result["threshold"] == 0.2 and result["model_name"] == "simple"


def test_unknown_model_rejected(service, fraud_tx):
    with pytest.raises(ServiceError, match="Unknown model"):
        service.predict(fraud_tx, model_name="magic")


def test_predict_many_counts_alerts(service, fraud_tx, normal_tx):
    out = service.predict_many([fraud_tx, normal_tx, fraud_tx])
    assert out["count"] == 3 and out["alerts"] == 2


def test_predict_many_names_the_bad_transaction(service, fraud_tx, normal_tx):
    bad = {**normal_tx, "amount": -1}
    with pytest.raises(InvalidTransactionError, match="Transaction #2"):
        service.predict_many([fraud_tx, bad])


def test_predict_many_enforces_batch_limit(service, fraud_tx, monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH_SIZE", 2)
    with pytest.raises(ServiceError, match="At most 2"):
        service.predict_many([fraud_tx] * 3)


def test_default_model_must_be_loaded(service):
    with pytest.raises(ServiceError, match="not loaded"):
        PredictionService(predictors={"simple": service.predictors["simple"]},
                          presets={}, default_model="robust")


def test_from_artifacts_loads_everything(artifacts_dir, fraud_tx):
    svc = PredictionService.from_artifacts(artifacts_dir)
    assert svc.models_loaded == ["robust", "simple"]
    assert "Balanced (default)" in svc.presets
    assert svc.predict(fraud_tx)["is_alert"]