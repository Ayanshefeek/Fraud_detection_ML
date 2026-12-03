"""Central configuration for the fraud detection app.

Every path, default and limit lives here and can be overridden with an
environment variable. Why: the same code must run on your laptop, inside a
Docker container, and on Hugging Face Spaces, and only the environment
differs (for example FRAUD_ARTIFACTS_DIR). Nothing else in the codebase
should hardcode file names or tunable numbers.

The model files themselves come from the Colab notebook export; this app
only *uses* them and never retrains.
"""

import os
from pathlib import Path

# --- Paths -------------------------------------------------------------
PROJECT_ROOT = Path(
    os.getenv("FRAUD_APP_ROOT", Path(__file__).resolve().parent.parent)
)
ARTIFACTS_DIR = Path(
    os.getenv("FRAUD_ARTIFACTS_DIR", PROJECT_ROOT / "model_artifacts")
)

# --- Model files (inside ARTIFACTS_DIR) ---------------------------------
# "robust": tuned model without the simulator's accounting-check feature.
# "simple": the 2-tree model that uses that feature (near-perfect on
#           PaySim because of a simulator artifact; see README).
MODEL_FILES = {
    "robust": "fraud_model_robust.joblib",
    "simple": "fraud_model_simple.joblib",
}
DEFAULT_MODEL = os.getenv("FRAUD_DEFAULT_MODEL", "robust")

PRESETS_FILE = "threshold_presets.json"
SAMPLES_FILE = "sample_transactions.json"

# Name of the alert-sensitivity preset used when none is chosen. Must match
# a key in threshold_presets.json.
DEFAULT_PRESET = "Balanced (default)"

# --- Explanations -------------------------------------------------------
# How many "why was this flagged" reasons to return per transaction.
TOP_REASONS = int(os.getenv("FRAUD_TOP_REASONS", "3"))

# --- API ------------------------------------------------------------------
API_VERSION = "0.1.0"
# Upper limit on transactions per /predict/batch call. Protects the service
# from one huge request tying up the server.
MAX_BATCH_SIZE = int(os.getenv("FRAUD_MAX_BATCH_SIZE", "100"))

# --- Logging -----------------------------------------------------------
LOG_LEVEL = os.getenv("FRAUD_LOG_LEVEL", "INFO").upper()