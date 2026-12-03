"""Application logic between the API and the predictor.

Why a service layer: the API file should only translate HTTP into function
calls. Rules like "pick either a sensitivity preset or a raw threshold, not
both" are business logic, so they live here where they can be tested without
starting a web server, and where the Streamlit demo can reuse them.

Design decisions:
- Models and presets are loaded once at startup (PredictionService.from_artifacts)
  so a missing or broken model file stops the service immediately instead of
  failing on the first request.
- Sensitivity presets were computed on validation data for the 'robust'
  model's scores. Applying them to another model would give meaningless
  thresholds, so that combination is rejected with a clear message.
"""

import logging
from pathlib import Path

from fraud_app import config, model_loader
from fraud_app.predictor import FraudPredictor
from fraud_app.validation import InvalidTransactionError

logger = logging.getLogger(__name__)


class ServiceError(ValueError):
    """Raised for a request that is well-formed but cannot be served as asked."""


class PredictionService:
    def __init__(
        self,
        predictors: dict[str, FraudPredictor],
        presets: dict[str, dict],
        default_model: str | None = None,
    ):
        self.predictors = predictors
        self.presets = presets
        self.default_model = default_model or config.DEFAULT_MODEL
        if self.default_model not in predictors:
            raise ServiceError(f"Default model '{self.default_model}' is not loaded")

    @classmethod
    def from_artifacts(cls, artifacts_dir: str | Path | None = None) -> "PredictionService":
        """Load every model plus the sensitivity presets from disk."""
        predictors = {}
        for name in config.MODEL_FILES:
            bundle = model_loader.get_bundle(name, artifacts_dir)
            predictors[name] = FraudPredictor(bundle=bundle, model_name=name)
        presets = model_loader.load_presets(artifacts_dir)
        logger.info("Service ready: models=%s, presets=%s", sorted(predictors), sorted(presets))
        return cls(predictors=predictors, presets=presets)

    @property
    def models_loaded(self) -> list[str]:
        return sorted(self.predictors)

    def models_info(self) -> list[dict]:
        return [p.metadata for p in self.predictors.values()]

    def _predictor(self, model_name: str | None) -> tuple[str, FraudPredictor]:
        name = model_name or self.default_model
        if name not in self.predictors:
            raise ServiceError(f"Unknown model '{name}'. Loaded: {self.models_loaded}")
        return name, self.predictors[name]

    def _resolve_threshold(
        self, model_name: str, sensitivity: str | None, threshold: float | None
    ) -> tuple[float | None, str | None]:
        """Turn the request's sensitivity/threshold choice into one threshold."""
        if sensitivity is not None and threshold is not None:
            raise ServiceError("Provide either 'sensitivity' or 'threshold', not both")
        if sensitivity is None:
            return threshold, None
        if model_name != "robust":
            raise ServiceError(
                "Sensitivity presets were computed for the 'robust' model only; "
                "use 'threshold' with other models"
            )
        if sensitivity not in self.presets:
            raise ServiceError(
                f"Unknown sensitivity '{sensitivity}'. Available: {sorted(self.presets)}"
            )
        return float(self.presets[sensitivity]["threshold"]), sensitivity

    def predict(
        self,
        transaction: dict,
        model_name: str | None = None,
        sensitivity: str | None = None,
        threshold: float | None = None,
    ) -> dict:
        name, predictor = self._predictor(model_name)
        used_threshold, preset_name = self._resolve_threshold(name, sensitivity, threshold)
        result = predictor.predict(transaction, threshold=used_threshold).to_dict()
        result["sensitivity"] = preset_name
        return result

    def predict_many(
        self,
        transactions: list[dict],
        model_name: str | None = None,
        sensitivity: str | None = None,
        threshold: float | None = None,
    ) -> dict:
        if len(transactions) > config.MAX_BATCH_SIZE:
            raise ServiceError(f"At most {config.MAX_BATCH_SIZE} transactions per batch")
        results = []
        for i, tx in enumerate(transactions, start=1):
            try:
                results.append(self.predict(tx, model_name, sensitivity, threshold))
            except InvalidTransactionError as exc:
                raise InvalidTransactionError(f"Transaction #{i}: {exc}") from exc
        return {
            "count": len(results),
            "alerts": sum(r["is_alert"] for r in results),
            "results": results,
        }