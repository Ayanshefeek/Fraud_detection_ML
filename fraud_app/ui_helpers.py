"""Pure helper functions for the Streamlit demo (no Streamlit imports here).

Why a separate file: everything that turns model output into human-readable
text (formatting a feature value, describing a sensitivity preset, choosing
the verdict wording) is plain Python, so it can be unit tested without
starting a web page. streamlit_app.py then only handles layout and widgets.
Keeping the two apart also means the wording can change without touching
the UI code, and the UI can be redesigned without touching the wording.
"""

# Features whose value is an amount of money.
_MONEY_FEATURES = {
    "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
    "newbalanceDest", "error_balance_orig", "error_balance_dest",
}
# Features that are 0/1 flags: shown as Yes / No.
_FLAG_FEATURES = {"orig_emptied", "dest_empty_before", "dest_empty_after", "type_TRANSFER"}


def format_feature_value(feature: str, value: float) -> str:
    """Show a feature's value the way a person would read it."""
    if feature in _FLAG_FEATURES:
        return "Yes" if value >= 0.5 else "No"
    if feature in _MONEY_FEATURES:
        return f"{value:,.2f}"
    if feature == "hour_of_day":
        return f"{int(value):02d}:00"
    if feature == "amount_log":
        return f"{value:.2f}"
    return f"{value:g}"


def reason_rows(reasons: list[dict]) -> list[dict]:
    """Turn raw reasons into rows for display.

    `share` is each reason's fraction of the total push toward fraud among
    the reasons shown (0-1), used for a small strength bar.
    """
    total = sum(r["contribution"] for r in reasons)
    return [
        {
            "label": r["label"],
            "value": format_feature_value(r["feature"], r["value"]),
            "share": (r["contribution"] / total) if total > 0 else 0.0,
        }
        for r in reasons
    ]


def ordered_presets(presets: dict[str, dict]) -> list[str]:
    """Preset names from most sensitive (low threshold, more alerts) to strictest."""
    return sorted(presets, key=lambda name: presets[name]["threshold"])


def describe_preset(preset: dict) -> str:
    """One plain sentence about what a sensitivity setting does (validation data)."""
    return (
        f"About {preset['alerts_per_100k_transactions']:,.0f} alerts per 100,000 "
        f"scored transactions. Catches {preset['recall']:.0%} of fraud; "
        f"{preset['precision']:.0%} of alerts are real fraud "
        "(measured on validation data)."
    )


def describe_transaction(tx: dict) -> str:
    """A transaction in one readable sentence."""
    return (
        f"{tx['type']} of {tx['amount']:,.2f} in simulation hour {int(tx['step'])}. "
        f"Sender balance {tx['oldbalanceOrg']:,.2f} → {tx['newbalanceOrig']:,.2f}; "
        f"receiver balance {tx['oldbalanceDest']:,.2f} → {tx['newbalanceDest']:,.2f}."
    )


def verdict(result: dict) -> tuple[str, str]:
    """Return (kind, headline); kind is 'alert', 'ok' or 'not_scored'."""
    if not result["scored_by_model"]:
        return "not_scored", "Not scored: this transaction type is outside what the model covers"
    if result["is_alert"]:
        return "alert", "ALERT: this transaction looks like fraud"
    return "ok", "No alert: this transaction looks normal"


def compare_to_label(result: dict, is_fraud: int | None) -> str | None:
    """Compare the decision with the dataset's true label, when we have one."""
    if is_fraud is None:
        return None
    alert, fraud = bool(result["is_alert"]), bool(is_fraud)
    if alert and fraud:
        return "Correct: it was real fraud and the model raised an alert."
    if not alert and not fraud:
        return "Correct: it was legitimate and the model stayed quiet."
    if alert and not fraud:
        return "False alarm: it was legitimate but the model raised an alert."
    return "Missed fraud: it was real fraud but no alert was raised at this sensitivity."