"""Load the trained model bundles and their companion files from disk.

A "bundle" is one .joblib file written by the Colab notebook. It holds the
model together with everything needed to use it correctly: the feature names
it expects (in order), the alert threshold, the transaction types it
handles, test-set metrics, and the library versions it was trained with.
Keeping these together means the app cannot pair a model with the wrong
threshold or feature list.

Design decisions:
- Loading is lazy and cached (one dict at module level): reading and
  unpickling a model is slow, so it happens once per process, not per
  request.
- Version mismatches only log a warning. A different library version often
  still works, but pickled models are not guaranteed to be portable, so we
  tell you rather than silently risking wrong answers or refusing to start.
- Security note: joblib files are pickles; only load files you created.
"""

import json
import logging
from pathlib import Path

import joblib
import lightgbm
import sklearn

from fraud_app import config

logger = logging.getLogger(__name__)

REQUIRED_BUNDLE_KEYS = {
    "model",
    "feature_columns",
    "threshold",
    "modeled_types",
    "versions",
}

_BUNDLE_CACHE: dict[str, dict] = {}


class BundleError(RuntimeError):
    """Raised when a model file is missing pieces or cannot be used."""


def _check_versions(bundle: dict, path: Path) -> None:
    installed = {"scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__}
    trained = bundle.get("versions", {})
    for lib, current in installed.items():
        if lib in trained and trained[lib] != current:
            logger.warning(
                "%s: trained with %s %s but %s is installed; predictions may "
                "differ or loading may fail. Pin the trained version in requirements.txt.",
                path.name,
                lib,
                trained[lib],
                current,
            )


def load_bundle(path: str | Path) -> dict:
    """Read one bundle file and check that it has everything we need."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Unzip the Colab export into "
            f"'{config.ARTIFACTS_DIR}' or set FRAUD_ARTIFACTS_DIR."
        )

    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise BundleError(f"{path.name} is not a model bundle (expected a dict)")
    missing = REQUIRED_BUNDLE_KEYS - set(bundle)
    if missing:
        raise BundleError(f"{path.name} is missing keys: {sorted(missing)}")
    if not 0.0 <= float(bundle["threshold"]) <= 1.0:
        raise BundleError(f"{path.name} has a threshold outside 0-1: {bundle['threshold']}")
    if not hasattr(bundle["model"], "predict_proba"):
        raise BundleError(f"{path.name} does not contain a model with predict_proba")

    _check_versions(bundle, path)
    logger.info(
        "Loaded %s (%d features, default threshold %.4f)",
        path.name,
        len(bundle["feature_columns"]),
        float(bundle["threshold"]),
    )
    return bundle


def get_bundle(model_name: str | None = None, artifacts_dir: str | Path | None = None) -> dict:
    """Return the cached bundle for 'robust' or 'simple', loading it on first use."""
    model_name = model_name or config.DEFAULT_MODEL
    if model_name not in config.MODEL_FILES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(config.MODEL_FILES)}"
        )
    artifacts_dir = Path(artifacts_dir) if artifacts_dir else config.ARTIFACTS_DIR
    path = (artifacts_dir / config.MODEL_FILES[model_name]).resolve()

    key = str(path)
    if key not in _BUNDLE_CACHE:
        _BUNDLE_CACHE[key] = load_bundle(path)
    return _BUNDLE_CACHE[key]


def clear_cache() -> None:
    """Forget loaded models (used by tests and when files are replaced)."""
    _BUNDLE_CACHE.clear()


def _read_json(filename: str, artifacts_dir: str | Path | None) -> object:
    artifacts_dir = Path(artifacts_dir) if artifacts_dir else config.ARTIFACTS_DIR
    path = artifacts_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_presets(artifacts_dir: str | Path | None = None) -> dict[str, dict]:
    """Alert-sensitivity presets (threshold + validation statistics)."""
    data = _read_json(config.PRESETS_FILE, artifacts_dir)
    presets = data.get("presets") if isinstance(data, dict) else None
    if not presets:
        raise BundleError(f"{config.PRESETS_FILE} has no 'presets' section")
    return presets


def load_sample_transactions(artifacts_dir: str | Path | None = None) -> list[dict]:
    """Example transactions from the test set, for demos and smoke tests."""
    data = _read_json(config.SAMPLES_FILE, artifacts_dir)
    if not isinstance(data, list):
        raise BundleError(f"{config.SAMPLES_FILE} should contain a list of transactions")
    return data