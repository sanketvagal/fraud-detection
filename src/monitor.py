"""Run drift monitoring simulation."""

import mlflow

from src.data.preprocess import preprocess_pipeline
from src.data.split import chrono_split
from src.monitoring.drift import log_drift_to_mlflow, simulate_drift_over_time


def main():
    mlflow.set_experiment("fraud-detection")

    df, feature_cols, scaler = preprocess_pipeline()
    splits = chrono_split(df, feature_cols)

    print("\n" + "=" * 50)
    print("Drift Monitoring Simulation")
    print("=" * 50)
    reports = simulate_drift_over_time(splits, feature_cols, n_windows=5)
    log_drift_to_mlflow(reports)


if __name__ == "__main__":
    main()
