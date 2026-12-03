"""Explain why the model scored a transaction the way it did.

LightGBM can report, for each prediction, how much every feature pushed the
score up or down (`pred_contrib=True`, SHAP-style values in log-odds units).
A positive number means "this feature pushed the transaction toward fraud";
bigger means stronger. We return only the strongest positive contributors,
because "why was this flagged?" is the question an analyst asks.

Design decision: use LightGBM's built-in contributions instead of the `shap`
library. Same idea for tree models, no extra dependency to install in the
Docker image or on Hugging Face, and fast enough to run per request.
"""

import numpy as np
import pandas as pd

# Plain-language names for the model's features (shown in the UI and API).
FEATURE_LABELS = {
    "amount": "Transaction amount",
    "amount_log": "Transaction amount (log scale)",
    "oldbalanceOrg": "Sender's balance before the transaction",
    "newbalanceOrig": "Sender's balance after the transaction",
    "oldbalanceDest": "Receiver's balance before the transaction",
    "newbalanceDest": "Receiver's balance after the transaction",
    "error_balance_orig": "Sender's balances don't add up with the amount",
    "error_balance_dest": "Receiver's balances don't add up with the amount",
    "orig_emptied": "Sender's account was emptied to zero",
    "dest_empty_before": "Receiver's account was empty before",
    "dest_empty_after": "Receiver's account is still empty after",
    "hour_of_day": "Hour of day",
    "type_TRANSFER": "Transaction type is TRANSFER",
}


def top_reasons(model, X: pd.DataFrame, k: int) -> list[dict]:
    """Return up to k features that pushed this single row toward fraud."""
    contributions = np.asarray(model.predict(X, pred_contrib=True))[0]
    contributions = contributions[:-1]  # last value is the model's base score, not a feature

    order = np.argsort(-contributions)
    reasons = []
    for idx in order[:k]:
        if contributions[idx] <= 0:
            break
        name = X.columns[idx]
        reasons.append(
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "value": float(X.iloc[0, idx]),
                "contribution": float(contributions[idx]),
            }
        )
    return reasons