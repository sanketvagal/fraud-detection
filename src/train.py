"""Train both models in separate processes to avoid OpenMP conflicts."""

import subprocess
import sys


def run(script):
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={
            "PYTHONPATH": ".",
            "KMP_DUPLICATE_LIB_OK": "TRUE",
            "PATH": "",
            "HOME": __import__("os").environ["HOME"],
        },
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"Script exited with code {result.returncode}")


TRAIN_XGB = """
import mlflow
mlflow.set_experiment("fraud-detection")
from src.data.preprocess import preprocess_pipeline
from src.data.split import chrono_split
from src.models.xgboost_model import train_xgboost

df, feature_cols, scaler = preprocess_pipeline()
splits = chrono_split(df, feature_cols)
train_xgboost(splits, n_trials=30)
"""

TRAIN_NN = """
import mlflow
mlflow.set_experiment("fraud-detection")
from src.data.preprocess import preprocess_pipeline
from src.data.split import chrono_split
from src.models.neural_net import train_neural_net

df, feature_cols, scaler = preprocess_pipeline()
splits = chrono_split(df, feature_cols)
train_neural_net(splits, epochs=30)
"""

if __name__ == "__main__":
    print("=" * 50)
    print("Training XGBoost...")
    print("=" * 50)
    run(TRAIN_XGB)

    print("\n" + "=" * 50)
    print("Training FraudNet...")
    print("=" * 50)
    run(TRAIN_NN)

    print("\nDone. Run 'mlflow ui' to compare results.")
