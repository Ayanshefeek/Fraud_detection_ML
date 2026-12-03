"""Smoke tests for the Streamlit page using Streamlit's built-in AppTest.

AppTest runs the script without a browser, so these catch crashes (typos,
bad widget arguments) and check the main behaviors: a sample is scored, the
sensitivity control changes the decision, and bad input shows a message.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fraud_app import config

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture
def app(artifacts_dir, monkeypatch):
    # Two presets so the sensitivity slider is shown.
    (artifacts_dir / "threshold_presets.json").write_text(json.dumps({
        "model": "test", "computed_on": "validation set",
        "presets": {
            "Balanced (default)": {"threshold": 0.5, "review_cost": 1000,
                                   "alerts_per_100k_transactions": 600.0, "precision": 0.5, "recall": 0.9},
            "Strict": {"threshold": 0.9999999, "review_cost": 100000,
                       "alerts_per_100k_transactions": 10.0, "precision": 0.99, "recall": 0.1},
        }}))
    monkeypatch.setattr(config, "ARTIFACTS_DIR", artifacts_dir)
    at = AppTest.from_file(APP, default_timeout=30)
    return at.run()


def texts(elements):
    return " ".join(e.value for e in elements)


def test_page_loads_without_error(app):
    assert not app.exception
    assert app.title[0].value.endswith("Fraud Detection Demo")


def test_first_sample_is_flagged_with_reasons(app):
    assert not app.exception
    assert any("ALERT" in e.value for e in app.error)
    assert "Why it was flagged" in texts(app.markdown)


def test_strict_sensitivity_removes_the_alert(app):
    app.sidebar.select_slider[0].set_value("Strict").run()
    assert not app.exception
    assert not any("ALERT" in e.value for e in app.error)
    assert any("No alert" in e.value for e in app.success)


def test_normal_sample_is_not_flagged(app):
    app.selectbox[0].select_index(1).run()      # second sample is the normal one
    assert not any("ALERT" in e.value for e in app.error)
    assert any("Correct" in c.value for c in app.caption)


def test_simple_model_hides_sensitivity_slider(app):
    app.sidebar.radio[0].set_value("simple").run()
    assert not app.exception
    assert len(app.sidebar.select_slider) == 0


def test_manual_entry_scores_after_submit(app):
    app.button[0].click().run()                 # form's "Score this transaction"
    assert not app.exception
    assert "manual_tx" in app.session_state