"""Train and save the XGBoost model + scaler for API serving."""

from pathlib import Path

import joblib

from src.data.preprocess import preprocess_pipeline
from src.data.split import chrono_split
from src.models.xgboost_model import train_xgboost


def main():
    Path("models").mkdir(exist_ok=True)

    df, feature_cols, scaler = preprocess_pipeline()
    splits = chrono_split(df, feature_cols)
    model = train_xgboost(splits, n_trials=10)  # fewer trials for quick save

    joblib.dump(model, "models/xgboost_model.joblib")
    joblib.dump(scaler, "models/scaler.joblib")
    joblib.dump(feature_cols, "models/feature_names.joblib")
    print("\nSaved to models/")


if __name__ == "__main__":
    main()
