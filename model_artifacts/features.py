"""Feature engineering for the fraud model (shared by training and the app).

A model only understands numbers, so we turn each transaction into a row of
numbers ("features"). Raw columns are kept, and we add clues that make
fraud easier to spot:
- error_balance_orig / error_balance_dest: does the money that left the
  sender (or arrived at the receiver) match the amount? Honest transactions
  give ~0, mismatches are clues.
- orig_emptied: sender's account was wiped to exactly zero.
- dest_empty_before / dest_empty_after: receiver's account was empty.
- hour_of_day: 'step' counts hours, so step % 24 is the hour of the day.
- type_TRANSFER: 1 if TRANSFER, 0 if CASH_OUT. This is "one-hot encoding":
  text categories become 0/1 columns. With only two types, one column is
  enough (0 already means CASH_OUT).

Money errors are computed in float64 first and stored as float32 after,
because float32 alone would blur tiny differences ("exactly 0" vs "almost").
"""

import numpy as np
import pandas as pd

MODELED_TYPES = ["TRANSFER", "CASH_OUT"]

FEATURE_COLUMNS = [
    "amount", "amount_log",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "error_balance_orig", "error_balance_dest",
    "orig_emptied", "dest_empty_before", "dest_empty_after",
    "hour_of_day", "type_TRANSFER",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return FEATURE_COLUMNS plus 'step' (and 'isFraud' if df has it)."""
    bad = set(df["type"].astype(str).unique()) - set(MODELED_TYPES)
    if bad:
        raise ValueError(f"Unsupported transaction types: {sorted(bad)}")

    amount = df["amount"].astype("float64")
    old_orig = df["oldbalanceOrg"].astype("float64")
    new_orig = df["newbalanceOrig"].astype("float64")
    old_dest = df["oldbalanceDest"].astype("float64")
    new_dest = df["newbalanceDest"].astype("float64")

    out = pd.DataFrame({
        "amount": amount,
        "amount_log": np.log1p(amount),
        "oldbalanceOrg": old_orig,
        "newbalanceOrig": new_orig,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
        "error_balance_orig": new_orig + amount - old_orig,
        "error_balance_dest": old_dest + amount - new_dest,
        "orig_emptied": ((old_orig > 0) & (new_orig == 0)).astype("int8"),
        "dest_empty_before": (old_dest == 0).astype("int8"),
        "dest_empty_after": (new_dest == 0).astype("int8"),
        "hour_of_day": (df["step"] % 24).astype("int8"),
        "type_TRANSFER": (df["type"] == "TRANSFER").astype("int8"),
    }, index=df.index)[FEATURE_COLUMNS]

    float_cols = out.select_dtypes("float64").columns
    out[float_cols] = out[float_cols].astype("float32")

    # Kept for splitting and scoring; the model itself must not see these.
    out["step"] = df["step"].to_numpy()
    if "isFraud" in df.columns:
        out["isFraud"] = df["isFraud"].to_numpy()
    return out.reset_index(drop=True)
