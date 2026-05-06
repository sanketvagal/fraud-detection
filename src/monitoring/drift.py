"""Drift detection using Kolmogorov-Smirnov test on feature distributions."""

from datetime import datetime

import mlflow
import numpy as np
from scipy.stats import ks_2samp


def detect_drift(
    reference: np.ndarray,
    current: np.ndarray,
    feature_names: list[str],
    p_threshold: float = 0.05,
    drift_fraction_threshold: float = 0.2,
) -> dict:
    """Compare feature distributions between reference and current data.

    Args:
        reference: Training data features (n_samples, n_features)
        current: New data features (n_samples, n_features)
        feature_names: Column names for reporting
        p_threshold: KS test significance level
        drift_fraction_threshold: Fraction of features that must drift to trigger alert

    Returns:
        Dict with per-feature results, summary stats, and alert flag.
    """
    n_features = reference.shape[1]
    results = []

    for i in range(n_features):
        stat, p_value = ks_2samp(reference[:, i], current[:, i])
        drifted = p_value < p_threshold
        results.append(
            {
                "feature": feature_names[i],
                "ks_statistic": round(stat, 4),
                "p_value": round(p_value, 6),
                "drifted": drifted,
            }
        )

    drifted_features = [r for r in results if r["drifted"]]
    drift_fraction = len(drifted_features) / n_features

    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_features": n_features,
        "drifted_count": len(drifted_features),
        "drift_fraction": round(drift_fraction, 3),
        "alert": drift_fraction >= drift_fraction_threshold,
        "top_drifted": sorted(
            drifted_features, key=lambda x: x["ks_statistic"], reverse=True
        )[:10],
        "all_results": results,
    }

    return summary


def simulate_drift_over_time(
    splits: dict,
    feature_names: list[str],
    n_windows: int = 5,
) -> list[dict]:
    """Slice test set into time windows and check each for drift.

    Simulates monitoring a deployed model over time.
    """
    X_train = splits["X_train"]
    X_test = splits["X_test"]

    window_size = len(X_test) // n_windows
    reports = []

    for i in range(n_windows):
        start = i * window_size
        end = start + window_size if i < n_windows - 1 else len(X_test)
        window = X_test[start:end]

        report = detect_drift(X_train, window, feature_names)
        report["window"] = i + 1
        report["samples"] = end - start
        reports.append(report)

        status = "ALERT" if report["alert"] else "OK"
        print(
            f"Window {i+1}: {report['drifted_count']}/{report['total_features']} "
            f"features drifted ({report['drift_fraction']:.1%}) — {status}"
        )

    return reports


def log_drift_to_mlflow(reports: list[dict]):
    """Log drift monitoring results to MLflow."""
    with mlflow.start_run(run_name="drift_monitoring"):
        for report in reports:
            w = report["window"]
            mlflow.log_metrics(
                {
                    f"window_{w}_drifted_count": report["drifted_count"],
                    f"window_{w}_drift_fraction": report["drift_fraction"],
                    f"window_{w}_alert": int(report["alert"]),
                }
            )

        # Summary
        alerts = sum(1 for r in reports if r["alert"])
        mlflow.log_metrics(
            {
                "total_windows": len(reports),
                "total_alerts": alerts,
            }
        )
        print(
            f"\nDrift monitoring logged. {alerts}/{len(reports)} windows triggered alerts."
        )
