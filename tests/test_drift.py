"""Tests for drift detection."""

import numpy as np
import pytest

from src.monitoring.drift import detect_drift


@pytest.fixture
def feature_names():
    return [f"f{i}" for i in range(5)]


def test_no_drift_same_distribution(feature_names):
    np.random.seed(42)
    ref = np.random.randn(1000, 5)
    cur = np.random.randn(1000, 5)
    result = detect_drift(ref, cur, feature_names)
    assert result["alert"] is False
    assert result["drifted_count"] <= 1  # allow 1 false positive


def test_drift_detected_shifted_distribution(feature_names):
    np.random.seed(42)
    ref = np.random.randn(1000, 5)
    cur = np.random.randn(1000, 5) + 3  # shift all features
    result = detect_drift(ref, cur, feature_names)
    assert result["alert"] is True
    assert result["drifted_count"] >= 4


def test_partial_drift(feature_names):
    np.random.seed(42)
    ref = np.random.randn(1000, 5)
    cur = ref.copy()
    cur[:, 0] += 5  # shift only 1 feature
    result = detect_drift(ref, cur, feature_names)
    assert result["drifted_count"] >= 1
    assert result["all_results"][0]["drifted"] == True
