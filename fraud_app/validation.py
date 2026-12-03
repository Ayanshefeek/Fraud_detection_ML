"""Check and normalize one incoming transaction before it reaches the model.

Why a separate step: the model will happily score nonsense (negative
amounts, text where a number belongs) and return a confident-looking number.
Rejecting bad input here, with a clear message, keeps wrong answers from
looking right. The same function serves the API and the UI.

Extra keys (such as 'isFraud' in the sample file) are ignored on purpose, so
labeled examples can be passed straight in.
"""

import math
from collections.abc import Mapping

VALID_TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"}
MONEY_FIELDS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
REQUIRED_FIELDS = ["step", "type"] + MONEY_FIELDS


class InvalidTransactionError(ValueError):
    """Raised when a transaction is missing fields or has unusable values."""


def clean_transaction(raw: Mapping) -> dict:
    """Return a new dict with exactly the required fields, correctly typed."""
    missing = [f for f in REQUIRED_FIELDS if raw.get(f) is None]
    if missing:
        raise InvalidTransactionError(f"Missing required fields: {missing}")

    tx: dict = {}

    tx_type = str(raw["type"]).strip().upper()
    if tx_type not in VALID_TYPES:
        raise InvalidTransactionError(
            f"Unknown transaction type '{raw['type']}'. Expected one of {sorted(VALID_TYPES)}"
        )
    tx["type"] = tx_type

    try:
        step_value = float(raw["step"])
    except (TypeError, ValueError):
        raise InvalidTransactionError(f"'step' must be a whole number, got {raw['step']!r}")
    if not math.isfinite(step_value) or step_value != int(step_value) or step_value < 1:
        raise InvalidTransactionError(f"'step' must be a whole number >= 1, got {raw['step']!r}")
    tx["step"] = int(step_value)

    for field in MONEY_FIELDS:
        try:
            value = float(raw[field])
        except (TypeError, ValueError):
            raise InvalidTransactionError(f"'{field}' must be a number, got {raw[field]!r}")
        if not math.isfinite(value):
            raise InvalidTransactionError(f"'{field}' must be a finite number, got {raw[field]!r}")
        if value < 0:
            raise InvalidTransactionError(f"'{field}' cannot be negative, got {value}")
        tx[field] = value

    return tx