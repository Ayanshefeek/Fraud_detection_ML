"""Shared fixtures: a tiny stand-in model so tests never need your real files.

The synthetic data has an obvious fraud pattern (sender drained, receiver
empty). A small LightGBM learns it in a second, which lets tests check real
behavior (fraud scores high, normal scores low) without loading the 6 MB
exported model or any dataset.
"""

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import sklearn

from fraud_app import features, model_loader


def make_training_frame(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = (rng.random(n) < 0.10).astype("int8")
    amount = rng.uniform(100, 5000, n)
    old_orig = amount + rng.uniform(1, 5000, n)
    old_dest = rng.uniform(1, 20000, n)
    new_orig = old_orig - amount
    new_dest = old_dest + amount

    f = is_fraud == 1
    old_orig[f], new_orig[f] = amount[f], 0.0      # sender fully drained
    old_dest[f], new_dest[f] = 0.0, 0.0            # receiver stays empty

    return pd.DataFrame(
        {
            "step": rng.integers(1, 744, n).astype("int32"),
            "type": rng.choice(["TRANSFER", "CASH_OUT"], n),
            "amount": amount,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": is_fraud,
        }
    )


@pytest.fixture(scope="session")
def synthetic_bundle() -> dict:
    feats = features.build_features(make_training_frame())
    cols = features.FEATURE_COLUMNS
    model = lgb.LGBMClassifier(
        n_estimators=60, learning_rate=0.1, num_leaves=15, random_state=0, verbose=-1
    ).fit(feats[cols], feats["isFraud"])
    return {
        "model": model,
        "feature_columns": cols,
        "threshold": 0.5,
        "review_cost_assumption": 1000.0,
        "test_metrics": {},
        "modeled_types": features.MODELED_TYPES,
        "versions": {"scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__},
    }


@pytest.fixture
def fraud_tx() -> dict:
    """Looks like the training fraud pattern: sender drained, receiver empty."""
    return {"step": 10, "type": "TRANSFER", "amount": 2000.0,
            "oldbalanceOrg": 2000.0, "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


@pytest.fixture
def normal_tx() -> dict:
    """Looks like a normal transaction: balances add up, receiver gets the money."""
    return {"step": 10, "type": "CASH_OUT", "amount": 500.0,
            "oldbalanceOrg": 4000.0, "newbalanceOrig": 3500.0,
            "oldbalanceDest": 8000.0, "newbalanceDest": 8500.0}


@pytest.fixture
def service(synthetic_bundle):
    """A PredictionService built from the stand-in model (no files, no server)."""
    from fraud_app.predictor import FraudPredictor
    from fraud_app.service import PredictionService

    predictors = {
        name: FraudPredictor(bundle=synthetic_bundle, model_name=name)
        for name in ("robust", "simple")
    }
    presets = {
        "Balanced (default)": {"review_cost": 1000, "threshold": 0.5,
                               "alerts_per_100k_transactions": 600.0, "precision": 0.5, "recall": 0.9},
        "Strict": {"review_cost": 100000, "threshold": 0.99,
                   "alerts_per_100k_transactions": 300.0, "precision": 0.9, "recall": 0.8},
    }
    return PredictionService(predictors=predictors, presets=presets)


@pytest.fixture
def artifacts_dir(tmp_path, synthetic_bundle, fraud_tx, normal_tx):
    """A temp folder laid out like the real model_artifacts/ export."""
    joblib.dump(synthetic_bundle, tmp_path / "fraud_model_robust.joblib")
    joblib.dump(synthetic_bundle, tmp_path / "fraud_model_simple.joblib")
    (tmp_path / "sample_transactions.json").write_text(
        json.dumps([{**fraud_tx, "isFraud": 1}, {**normal_tx, "isFraud": 0}])
    )
    (tmp_path / "threshold_presets.json").write_text(
        json.dumps({"model": "test", "computed_on": "validation set",
                    "presets": {"Balanced (default)": {"threshold": 0.5, "review_cost": 1000,
                                "alerts_per_100k_transactions": 600.0,
                                "precision": 0.5, "recall": 0.9}}})
    )
    model_loader.clear_cache()
    yield tmp_path
    model_loader.clear_cache()