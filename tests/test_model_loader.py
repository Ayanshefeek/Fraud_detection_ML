"""Tests for loading model files and companion JSON files."""

import json
import logging

import joblib
import pytest

from fraud_app import model_loader
from fraud_app.model_loader import BundleError


def test_get_bundle_loads_and_caches(artifacts_dir):
    first = model_loader.get_bundle("robust", artifacts_dir)
    second = model_loader.get_bundle("robust", artifacts_dir)
    assert first is second                      # loaded once, then cached
    assert hasattr(first["model"], "predict_proba")


def test_unknown_model_name_raises(artifacts_dir):
    with pytest.raises(ValueError, match="Unknown model"):
        model_loader.get_bundle("magic", artifacts_dir)


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Unzip the Colab export"):
        model_loader.load_bundle(tmp_path / "nope.joblib")


def test_bundle_missing_keys_raises(tmp_path):
    joblib.dump({"model": object()}, tmp_path / "bad.joblib")
    with pytest.raises(BundleError, match="missing keys"):
        model_loader.load_bundle(tmp_path / "bad.joblib")


def test_bundle_with_bad_threshold_raises(tmp_path, synthetic_bundle):
    joblib.dump({**synthetic_bundle, "threshold": 7.0}, tmp_path / "bad.joblib")
    with pytest.raises(BundleError, match="threshold"):
        model_loader.load_bundle(tmp_path / "bad.joblib")


def test_version_mismatch_logs_warning(tmp_path, synthetic_bundle, caplog):
    joblib.dump({**synthetic_bundle, "versions": {"lightgbm": "0.0.1"}}, tmp_path / "old.joblib")
    with caplog.at_level(logging.WARNING):
        model_loader.load_bundle(tmp_path / "old.joblib")
    assert "trained with lightgbm 0.0.1" in caplog.text


def test_load_presets_and_samples(artifacts_dir):
    presets = model_loader.load_presets(artifacts_dir)
    assert "Balanced (default)" in presets
    samples = model_loader.load_sample_transactions(artifacts_dir)
    assert len(samples) == 2 and samples[0]["isFraud"] == 1


def test_presets_without_section_raises(tmp_path):
    (tmp_path / "threshold_presets.json").write_text(json.dumps({"model": "x"}))
    with pytest.raises(BundleError, match="presets"):
        model_loader.load_presets(tmp_path)