"""Smoke tests for preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import engineer_features, get_feature_columns


@pytest.fixture
def sample_df():
    """Minimal dataframe mimicking Kaggle schema."""
    np.random.seed(42)
    n = 200
    df = pd.DataFrame(
        {
            "Time": np.sort(np.random.uniform(0, 172800, n)),
            "Amount": np.random.exponential(50, n),
            "Class": np.random.choice([0, 1], n, p=[0.95, 0.05]),
        }
    )
    # Add V1-V28 (PCA components)
    for i in range(1, 29):
        df[f"V{i}"] = np.random.randn(n)
    return df


def test_engineer_features_adds_columns(sample_df):
    result = engineer_features(sample_df)
    expected_new = [
        "hour_sin",
        "hour_cos",
        "log_amount",
        "time_delta",
        "amount_mean_5",
        "amount_std_5",
        "amount_ratio_5",
    ]
    for col in expected_new:
        assert col in result.columns, f"Missing column: {col}"


def test_engineer_features_no_nans(sample_df):
    result = engineer_features(sample_df)
    assert not result.isnull().any().any(), "NaN values found after engineering"


def test_feature_columns_excludes_target(sample_df):
    result = engineer_features(sample_df)
    cols = get_feature_columns(result)
    assert "Class" not in cols
    assert "Time" not in cols
    assert "Amount" not in cols
    assert len(cols) > 28  # V1-V28 + engineered
