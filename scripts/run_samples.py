"""Smoke test with the real exported model: score the sample transactions.

Run from the project root:  python -m scripts.run_samples
Prints, for each sample transaction and each model, the score, the alert
decision and the top reasons, next to the true label. This is the quickest
way to confirm the model files load correctly on this machine.
"""

import logging

from fraud_app import config, model_loader
from fraud_app.logging_utils import setup_logging
from fraud_app.predictor import FraudPredictor

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    samples = model_loader.load_sample_transactions()
    presets = model_loader.load_presets()

    logger.info("Sensitivity presets (computed on validation data):")
    for name, p in presets.items():
        logger.info(
            "  %-20s threshold=%.4f | alerts/100k=%.0f | precision=%.3f | recall=%.3f",
            name, p["threshold"], p["alerts_per_100k_transactions"], p["precision"], p["recall"],
        )

    for model_name in config.MODEL_FILES:
        predictor = FraudPredictor(model_name=model_name)
        logger.info("=== Model: %s (default threshold %.4f) ===", model_name, predictor.default_threshold)
        for i, tx in enumerate(samples, start=1):
            result = predictor.predict(tx)
            reasons = "; ".join(r["label"] for r in result.reasons) or "-"
            logger.info(
                "#%d %-8s amount=%-12.2f true_label=%s | score=%.4f alert=%-5s | reasons: %s",
                i, tx["type"], tx["amount"], tx.get("isFraud", "?"),
                result.score, result.is_alert, reasons,
            )


if __name__ == "__main__":
    main()