"""Chronological train/val/test split — simulates real deployment."""

import numpy as np
import pandas as pd


def chrono_split(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> dict:
    """Split by time order. No shuffle — prevents data leakage.

    Returns dict with X_train, y_train, X_val, y_val, X_test, y_test.
    """
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    splits = {}
    for name, start, end in [
        ("train", 0, train_end),
        ("val", train_end, val_end),
        ("test", val_end, n),
    ]:
        subset = df.iloc[start:end]
        splits[f"X_{name}"] = subset[feature_cols].values
        splits[f"y_{name}"] = subset["Class"].values
        fraud_count = subset["Class"].sum()
        print(
            f"{name}: {len(subset)} samples, {fraud_count} fraud "
            f"({fraud_count/len(subset)*100:.3f}%)"
        )

    return splits
