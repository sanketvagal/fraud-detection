"""Data loading, cleaning, and feature engineering."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_raw_data(path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
    """Load raw Kaggle credit card dataset."""
    df = pd.read_csv(path)
    print(
        f"Loaded {len(df)} transactions, {df['Class'].sum()} fraudulent "
        f"({df['Class'].mean()*100:.3f}%)"
    )
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time-windowed and interaction features.

    The dataset's 'Time' column is seconds from first transaction.
    We simulate rolling aggregates a bank would compute.
    """
    df = df.copy()

    # Hour of day (cyclic) — Time wraps every 86400s
    seconds_in_day = df["Time"] % 86400
    df["hour_sin"] = np.sin(2 * np.pi * seconds_in_day / 86400)
    df["hour_cos"] = np.cos(2 * np.pi * seconds_in_day / 86400)

    # Log-transform Amount (heavy right skew)
    df["log_amount"] = np.log1p(df["Amount"])

    # Rolling stats: for each tx, stats of previous N transactions
    # Sorted by time already, so we use rolling windows
    df = df.sort_values("Time").reset_index(drop=True)

    for window in [5, 15, 50]:
        rolled = df["Amount"].rolling(window, min_periods=1)
        df[f"amount_mean_{window}"] = rolled.mean()
        df[f"amount_std_{window}"] = rolled.std().fillna(0)
        # Ratio of current amount to rolling mean
        df[f"amount_ratio_{window}"] = df["Amount"] / df[
            f"amount_mean_{window}"
        ].replace(0, 1)

    # Time since previous transaction
    df["time_delta"] = df["Time"].diff().fillna(0)

    # Interaction: unusual amount + unusual timing
    df["amount_time_interaction"] = df["log_amount"] * df["time_delta"]

    return df


def scale_features(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Scale Amount and engineered features. V1-V28 are already PCA-scaled."""
    scaler = StandardScaler()
    cols_to_scale = [
        "Amount",
        "log_amount",
        "time_delta",
        "amount_time_interaction",
    ] + [
        c
        for c in df.columns
        if c.startswith("amount_mean")
        or c.startswith("amount_std")
        or c.startswith("amount_ratio")
    ]

    df = df.copy()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    return df, scaler


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all feature columns (exclude Time, Class, raw Amount)."""
    exclude = {"Time", "Class", "Amount"}
    return [c for c in df.columns if c not in exclude]


def preprocess_pipeline(
    path: str = "data/raw/creditcard.csv",
) -> tuple[pd.DataFrame, list[str], StandardScaler]:
    """Full preprocessing pipeline. Returns (df, feature_cols, scaler)."""
    df = load_raw_data(path)
    df = engineer_features(df)
    df, scaler = scale_features(df)
    feature_cols = get_feature_columns(df)
    print(f"Feature count: {len(feature_cols)}")
    return df, feature_cols, scaler
