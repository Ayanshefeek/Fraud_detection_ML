"""Tests for input checking."""

import pytest

from fraud_app.validation import InvalidTransactionError, clean_transaction


def test_valid_transaction_is_cleaned_and_typed(fraud_tx):
    raw = {**fraud_tx, "type": " transfer ", "amount": "2000", "step": 10.0, "isFraud": 1}
    tx = clean_transaction(raw)
    assert tx["type"] == "TRANSFER"
    assert tx["amount"] == 2000.0 and isinstance(tx["amount"], float)
    assert tx["step"] == 10 and isinstance(tx["step"], int)
    assert "isFraud" not in tx          # extra keys are dropped


@pytest.mark.parametrize("field", ["step", "type", "amount", "oldbalanceOrg",
                                   "newbalanceOrig", "oldbalanceDest", "newbalanceDest"])
def test_missing_field_raises(fraud_tx, field):
    del fraud_tx[field]
    with pytest.raises(InvalidTransactionError, match="Missing required fields"):
        clean_transaction(fraud_tx)


def test_none_value_counts_as_missing(fraud_tx):
    fraud_tx["amount"] = None
    with pytest.raises(InvalidTransactionError, match="Missing"):
        clean_transaction(fraud_tx)


def test_unknown_type_raises(fraud_tx):
    fraud_tx["type"] = "BITCOIN"
    with pytest.raises(InvalidTransactionError, match="Unknown transaction type"):
        clean_transaction(fraud_tx)


def test_negative_amount_raises(fraud_tx):
    fraud_tx["amount"] = -1
    with pytest.raises(InvalidTransactionError, match="cannot be negative"):
        clean_transaction(fraud_tx)


def test_non_numeric_amount_raises(fraud_tx):
    fraud_tx["amount"] = "lots"
    with pytest.raises(InvalidTransactionError, match="must be a number"):
        clean_transaction(fraud_tx)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_raises(fraud_tx, bad):
    fraud_tx["oldbalanceOrg"] = bad
    with pytest.raises(InvalidTransactionError, match="finite"):
        clean_transaction(fraud_tx)


@pytest.mark.parametrize("bad_step", [0, -3, 2.5, "abc"])
def test_bad_step_raises(fraud_tx, bad_step):
    fraud_tx["step"] = bad_step
    with pytest.raises(InvalidTransactionError, match="step"):
        clean_transaction(fraud_tx)