"""Tests for scoring transactions end to end (with a tiny stand-in model)."""

import pytest

from fraud_app.predictor import FraudPredictor
from fraud_app.validation import InvalidTransactionError


@pytest.fixture
def predictor(synthetic_bundle):
    return FraudPredictor(bundle=synthetic_bundle, model_name="robust")


def test_fraud_like_transaction_scores_high_and_alerts(predictor, fraud_tx):
    result = predictor.predict(fraud_tx)
    assert result.scored_by_model
    assert result.score > 0.9
    assert result.is_alert
    assert 1 <= len(result.reasons) <= 3
    assert all(r["contribution"] > 0 for r in result.reasons)


def test_normal_transaction_scores_low_and_no_alert(predictor, normal_tx):
    result = predictor.predict(normal_tx)
    assert result.score < 0.1
    assert not result.is_alert
    assert result.reasons == []          # reasons only explain alerts


def test_types_outside_the_model_are_not_scored(predictor, normal_tx):
    result = predictor.predict({**normal_tx, "type": "PAYMENT"})
    assert not result.scored_by_model
    assert not result.is_alert
    assert "not scored by the model" in result.note


def test_threshold_override_changes_the_decision(predictor, fraud_tx):
    strict = predictor.predict(fraud_tx, threshold=1.0)
    lenient = predictor.predict(fraud_tx, threshold=0.0)
    assert lenient.is_alert
    assert strict.threshold == 1.0 and lenient.threshold == 0.0
    assert strict.score == lenient.score         # same score, different decision


def test_invalid_threshold_raises(predictor, fraud_tx):
    with pytest.raises(ValueError, match="between 0 and 1"):
        predictor.predict(fraud_tx, threshold=1.5)


def test_invalid_transaction_raises(predictor, fraud_tx):
    fraud_tx["amount"] = -5
    with pytest.raises(InvalidTransactionError):
        predictor.predict(fraud_tx)


def test_top_k_limits_reasons(predictor, fraud_tx):
    assert len(predictor.predict(fraud_tx, top_k=1).reasons) == 1


def test_to_dict_has_expected_keys(predictor, fraud_tx):
    d = predictor.predict(fraud_tx).to_dict()
    assert set(d) == {"model_name", "scored_by_model", "score", "threshold",
                      "is_alert", "reasons", "note"}


def test_metadata_is_json_safe(synthetic_bundle):
    bundle = {**synthetic_bundle, "test_metrics": {"pr_auc": 0.9, "bad": float("nan")}}
    meta = FraudPredictor(bundle=bundle, model_name="robust").metadata
    assert meta["n_features"] == 13 and meta["default_threshold"] == 0.5
    assert meta["test_metrics"] == {"pr_auc": 0.9, "bad": None}


def test_predictor_loads_from_artifacts_dir(artifacts_dir, fraud_tx, monkeypatch):
    from fraud_app import config
    monkeypatch.setattr(config, "ARTIFACTS_DIR", artifacts_dir)
    result = FraudPredictor(model_name="simple").predict(fraud_tx)
    assert result.is_alert and result.model_name == "simple"