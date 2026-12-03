"""Score one transaction: validate -> features -> model -> decision + reasons.

This is the single place where a prediction is made. The FastAPI service and
the Streamlit demo both call FraudPredictor, so they can never disagree.

Design decisions:
- Features come from fraud_app.features.build_features, the exact file that
  was used for training in Colab. Re-implementing the feature math here
  would risk "training/serving skew" (the model seeing slightly different
  numbers in production than in training), which silently hurts accuracy.
- Transactions of a type the model was not trained on (PAYMENT, CASH_IN,
  DEBIT) are not sent to the model. In the training data fraud only
  occurred in TRANSFER and CASH_OUT, so these return "not alert" with a
  note saying so, rather than a made-up score.
- The alert threshold can be overridden per call, which is how the
  sensitivity presets work; the bundle's own threshold is the default.
- The model is injected through `bundle` (defaulting to the cached real
  one), so tests can use a tiny stand-in model.
"""

import logging
import math
from dataclasses import asdict, dataclass, field

import pandas as pd

from fraud_app import config, explain, features, model_loader
from fraud_app.validation import clean_transaction

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    model_name: str
    scored_by_model: bool       # False for types the model does not cover
    score: float                # 0-1 ranking score (not a literal probability)
    threshold: float
    is_alert: bool
    reasons: list[dict] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _finite_or_none(value):
    """JSON cannot carry NaN/inf, so report those as null."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class FraudPredictor:
    def __init__(self, bundle: dict | None = None, model_name: str | None = None):
        self.model_name = model_name or config.DEFAULT_MODEL
        self._bundle = bundle if bundle is not None else model_loader.get_bundle(self.model_name)
        self._model = self._bundle["model"]
        self._columns: list[str] = list(self._bundle["feature_columns"])
        self._modeled_types = set(self._bundle["modeled_types"])
        self.default_threshold = float(self._bundle["threshold"])

    @property
    def metadata(self) -> dict:
        """Facts about the loaded model, safe to return from an API."""
        return {
            "name": self.model_name,
            "default_threshold": self.default_threshold,
            "n_features": len(self._columns),
            "test_metrics": {
                k: _finite_or_none(v) for k, v in self._bundle.get("test_metrics", {}).items()
            },
            "versions": {k: str(v) for k, v in self._bundle.get("versions", {}).items()},
        }

    def predict(
        self,
        transaction: dict,
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> Prediction:
        tx = clean_transaction(transaction)  # raises InvalidTransactionError on bad input
        threshold = self.default_threshold if threshold is None else float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}")

        if tx["type"] not in self._modeled_types:
            return Prediction(
                model_name=self.model_name,
                scored_by_model=False,
                score=0.0,
                threshold=threshold,
                is_alert=False,
                note=(
                    f"Type {tx['type']} is not scored by the model: in the training "
                    f"data, fraud only occurred in {sorted(self._modeled_types)}."
                ),
            )

        feats = features.build_features(pd.DataFrame([tx]))
        X = feats[self._columns]
        score = float(self._model.predict_proba(X)[0, 1])
        is_alert = score >= threshold

        reasons = []
        if is_alert:
            reasons = explain.top_reasons(self._model, X, top_k or config.TOP_REASONS)

        logger.debug("type=%s amount=%.2f score=%.4f alert=%s", tx["type"], tx["amount"], score, is_alert)
        return Prediction(
            model_name=self.model_name,
            scored_by_model=True,
            score=score,
            threshold=threshold,
            is_alert=is_alert,
            reasons=reasons,
        )