"""Tests for the wording/formatting helpers used by the Streamlit demo."""

from fraud_app import ui_helpers as ui


def test_format_feature_values():
    assert ui.format_feature_value("dest_empty_after", 1.0) == "Yes"
    assert ui.format_feature_value("orig_emptied", 0.0) == "No"
    assert ui.format_feature_value("amount", 1234567.891) == "1,234,567.89"
    assert ui.format_feature_value("hour_of_day", 7.0) == "07:00"
    assert ui.format_feature_value("something_new", 2.5) == "2.5"


def test_reason_rows_shares_sum_to_one():
    reasons = [
        {"feature": "dest_empty_after", "label": "Receiver empty after", "value": 1.0, "contribution": 3.0},
        {"feature": "amount", "label": "Amount", "value": 181.0, "contribution": 1.0},
    ]
    rows = ui.reason_rows(reasons)
    assert rows[0] == {"label": "Receiver empty after", "value": "Yes", "share": 0.75}
    assert abs(sum(r["share"] for r in rows) - 1.0) < 1e-9
    assert ui.reason_rows([]) == []


def test_ordered_presets_most_sensitive_first():
    presets = {"Strict": {"threshold": 0.9}, "Loose": {"threshold": 0.1}, "Mid": {"threshold": 0.5}}
    assert ui.ordered_presets(presets) == ["Loose", "Mid", "Strict"]


def test_describe_preset_mentions_numbers():
    text = ui.describe_preset({"alerts_per_100k_transactions": 600.0, "precision": 0.5, "recall": 0.9})
    assert "600" in text and "90%" in text and "50%" in text


def test_verdict_kinds():
    base = {"scored_by_model": True, "is_alert": True}
    assert ui.verdict(base)[0] == "alert"
    assert ui.verdict({**base, "is_alert": False})[0] == "ok"
    assert ui.verdict({**base, "scored_by_model": False})[0] == "not_scored"


def test_compare_to_label_all_four_cases():
    alert, quiet = {"is_alert": True}, {"is_alert": False}
    assert ui.compare_to_label(alert, 1).startswith("Correct")
    assert ui.compare_to_label(quiet, 0).startswith("Correct")
    assert ui.compare_to_label(alert, 0).startswith("False alarm")
    assert ui.compare_to_label(quiet, 1).startswith("Missed fraud")
    assert ui.compare_to_label(alert, None) is None


def test_describe_transaction_contains_key_facts(fraud_tx):
    text = ui.describe_transaction(fraud_tx)
    assert "TRANSFER" in text and "2,000.00" in text