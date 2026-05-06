"""Train both models and compare."""

import mlflow

from src.data.preprocess import preprocess_pipeline
from src.data.split import chrono_split
from src.models.neural_net import train_neural_net
from src.models.xgboost_model import train_xgboost


def main():
    mlflow.set_experiment("fraud-detection")

    # Preprocess
    df, feature_cols, scaler = preprocess_pipeline()
    splits = chrono_split(df, feature_cols)

    # Train XGBoost
    print("\n" + "=" * 50)
    print("Training XGBoost...")
    print("=" * 50)
    xgb_model = train_xgboost(splits, n_trials=30)

    # Train Neural Net
    print("\n" + "=" * 50)
    print("Training FraudNet...")
    print("=" * 50)
    nn_model = train_neural_net(splits, epochs=30)

    print("\nDone. Run 'mlflow ui' to compare results.")


if __name__ == "__main__":
    main()
