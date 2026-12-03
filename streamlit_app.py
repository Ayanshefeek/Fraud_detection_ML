"""Streamlit demo: score a transaction and see why it was flagged.

Run locally:  streamlit run streamlit_app.py

Design decisions:
- The page calls PredictionService directly (the same class the FastAPI
  service uses), not the HTTP API. That keeps the demo deployable on its own
  (Hugging Face Spaces runs one process) while guaranteeing identical
  decisions to the API.
- The service is loaded once and cached (st.cache_resource). Streamlit re-runs
  this whole script on every click, so without caching the 6 MB models would
  be reloaded each time.
- The result is recomputed on every re-run instead of stored, so moving the
  sensitivity control instantly changes the verdict of the transaction on screen.
- All wording/formatting lives in fraud_app/ui_helpers.py (unit tested); this
  file only arranges widgets.
"""

import json

import pandas as pd
import streamlit as st

from fraud_app import config, model_loader, ui_helpers
from fraud_app.service import PredictionService, ServiceError
from fraud_app.validation import VALID_TYPES, InvalidTransactionError

st.set_page_config(page_title="Fraud Detection Demo", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_service(artifacts_dir: str) -> PredictionService:
    # artifacts_dir is a parameter so it is part of the cache key.
    return PredictionService.from_artifacts(artifacts_dir)


@st.cache_data
def get_samples(artifacts_dir: str) -> list[dict]:
    return model_loader.load_sample_transactions(artifacts_dir)


def load_everything():
    try:
        directory = str(config.ARTIFACTS_DIR)
        return get_service(directory), get_samples(directory)
    except Exception as exc:  # show a readable message instead of a stack trace
        st.error(f"Could not load the model files from `{config.ARTIFACTS_DIR}`: {exc}")
        st.stop()


# ---------------------------------------------------------------- sidebar
def sidebar_controls(service: PredictionService) -> tuple[str, str | None]:
    """Draw the sidebar and return (model_name, sensitivity preset or None)."""
    st.sidebar.header("Settings")
    model_name = st.sidebar.radio(
        "Model",
        options=list(service.models_loaded),
        index=list(service.models_loaded).index(service.default_model),
        format_func=lambda m: {"robust": "Robust (recommended)", "simple": "Simple (2 trees)"}.get(m, m),
        help="Robust: tuned model that cannot use the simulator's accounting-check shortcut. "
             "Simple: tiny model that uses that shortcut and scores almost perfectly on PaySim.",
    )

    sensitivity = None
    if model_name == "robust" and service.presets:
        names = ui_helpers.ordered_presets(service.presets)
        default = config.DEFAULT_PRESET if config.DEFAULT_PRESET in names else names[0]
        if len(names) > 1:
            st.sidebar.markdown("**Alert sensitivity**")
            sensitivity = st.sidebar.select_slider(
                "Alert sensitivity",
                options=names,
                value=default,
                label_visibility="collapsed",
                help="Left = more alerts (catch more fraud, more false alarms). "
                     "Right = fewer alerts (fewer false alarms, more fraud missed).",
            )
        else:
            sensitivity = names[0]
        st.sidebar.caption(ui_helpers.describe_preset(service.presets[sensitivity]))
    else:
        st.sidebar.caption(
            "This model uses its own built-in alert threshold. "
            "Sensitivity presets are available for the robust model."
        )

    meta = next(m for m in service.models_info() if m["name"] == model_name)
    with st.sidebar.expander("Model facts (test set)"):
        metrics = {k: v for k, v in meta["test_metrics"].items() if v is not None}
        if metrics:
            for key, value in metrics.items():
                st.write(f"**{key.replace('_', ' ')}**: {value:.4f}")
        else:
            st.write("No test metrics stored in this model file.")
        st.caption(f"{meta['n_features']} features, default threshold {meta['default_threshold']:.4f}")
    return model_name, sensitivity


# ----------------------------------------------------------------- result
def show_result(service, tx: dict, model_name: str, sensitivity: str | None, true_label=None):
    """Score `tx` and draw the verdict, score and reasons."""
    st.markdown(f"**Transaction:** {ui_helpers.describe_transaction(tx)}")
    try:
        result = service.predict(tx, model_name=model_name, sensitivity=sensitivity)
    except (InvalidTransactionError, ServiceError) as exc:
        st.error(str(exc))
        return

    kind, headline = ui_helpers.verdict(result)
    {"alert": st.error, "ok": st.success, "not_scored": st.info}[kind](headline)

    col1, col2 = st.columns(2)
    col1.metric("Fraud score", f"{result['score']:.4f}",
                help="Ranks how fraud-like the transaction is (0 to 1). Not a literal probability.")
    col2.metric("Alert threshold", f"{result['threshold']:.4f}",
                help="An alert is raised when the score reaches this number.")
    st.progress(min(max(result["score"], 0.0), 1.0))

    if result["note"]:
        st.caption(result["note"])

    if result["reasons"]:
        st.markdown("**Why it was flagged** (strongest signals first)")
        for row in ui_helpers.reason_rows(result["reasons"]):
            left, right = st.columns([3, 1])
            left.write(f"{row['label']}: **{row['value']}**")
            right.progress(row["share"])

    comparison = ui_helpers.compare_to_label(result, true_label)
    if comparison:
        st.caption(f"Dataset label check: {comparison}")

    with st.expander("Technical details"):
        st.json(result)


# ------------------------------------------------------------------- tabs
def sample_tab(service, samples, model_name, sensitivity):
    st.write("Pick a real transaction from the PaySim test data. "
             "Moving the sensitivity slider in the sidebar updates the verdict instantly.")
    labels = [
        f"#{i + 1}: {s['type']} of {s['amount']:,.0f}" for i, s in enumerate(samples)
    ]
    choice = st.selectbox("Sample transaction", range(len(samples)), format_func=lambda i: labels[i])
    sample = samples[choice]
    tx = {k: sample[k] for k in ("step", "type", "amount", "oldbalanceOrg",
                                 "newbalanceOrig", "oldbalanceDest", "newbalanceDest")}
    show_result(service, tx, model_name, sensitivity, sample.get("isFraud"))


def manual_tab(service, model_name, sensitivity):
    st.write("Type in your own transaction. Balances are the account balances "
             "before and after the transaction.")
    with st.form("manual_form"):
        c1, c2, c3 = st.columns(3)
        tx_type = c1.selectbox("Type", sorted(VALID_TYPES), index=sorted(VALID_TYPES).index("TRANSFER"))
        step = c2.number_input("Hour (step)", min_value=1, value=1, step=1,
                               help="Hour number in the simulation; only the hour of day matters.")
        amount = c3.number_input("Amount", min_value=0.0, value=181.0, step=100.0, format="%.2f")
        s1, s2 = st.columns(2)
        old_orig = s1.number_input("Sender balance before", min_value=0.0, value=181.0, step=100.0, format="%.2f")
        new_orig = s2.number_input("Sender balance after", min_value=0.0, value=0.0, step=100.0, format="%.2f")
        r1, r2 = st.columns(2)
        old_dest = r1.number_input("Receiver balance before", min_value=0.0, value=0.0, step=100.0, format="%.2f")
        new_dest = r2.number_input("Receiver balance after", min_value=0.0, value=0.0, step=100.0, format="%.2f")
        submitted = st.form_submit_button("Score this transaction")

    if submitted:
        st.session_state["manual_tx"] = {
            "step": int(step), "type": tx_type, "amount": amount,
            "oldbalanceOrg": old_orig, "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
        }
    if "manual_tx" in st.session_state:
        show_result(service, st.session_state["manual_tx"], model_name, sensitivity)


def main():
    st.title("🛡️ Fraud Detection Demo")
    st.caption("Trained on PaySim, a simulated mobile-money dataset. "
               "A demonstration of the method, not a production fraud system.")
    service, samples = load_everything()
    model_name, sensitivity = sidebar_controls(service)

    tab1, tab2, tab3 = st.tabs(["Try a sample", "Enter your own", "About & limits"])
    with tab1:
        sample_tab(service, samples, model_name, sensitivity)
    with tab2:
        manual_tab(service, model_name, sensitivity)
    with tab3:
        about_tab()


def about_tab():
    st.markdown(
        """
**What it does.** Scores a TRANSFER or CASH_OUT transaction for fraud with a LightGBM model and explains
the strongest signals behind an alert. Other types (PAYMENT, CASH_IN, DEBIT) had no fraud in the training
data, so they are not scored.

**Sensitivity.** Fraud is roughly 1 in 800 transactions overall, so the alert threshold is a business choice:
more alerts catch more fraud but cost more review time. The presets come from a cost-based analysis on
validation data.

**Honest limits.**
- PaySim is *simulated*. Real fraud is messier; these numbers do not transfer to a real bank.
- The *simple* model scores almost perfectly because it uses a bookkeeping quirk of the simulator
  (sender balances that don't add up). The *robust* model is built without it and is the fairer picture.
- Precision depends on how common fraud is. A real system would see far fewer frauds per transaction.
        """
    )


main()