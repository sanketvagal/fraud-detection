"""XGBoost baseline with Optuna hyperparameter tuning."""

import mlflow
import mlflow.xgboost
import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate(model, X, y, prefix="val") -> dict:
    """Compute fraud detection metrics. Returns dict for MLflow logging."""
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)
    metrics = {
        f"{prefix}_precision": precision_score(y, y_pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, y_pred, zero_division=0),
        f"{prefix}_f1": f1_score(y, y_pred, zero_division=0),
        f"{prefix}_auprc": average_precision_score(y, y_prob),
    }
    return metrics


def objective(trial, X_train, y_train, X_val, y_val):
    """Optuna objective — maximize validation AUPRC."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 10, 200),
        "random_state": 42,
        "eval_metric": "aucpr",
        "use_label_encoder": False,
    }

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    metrics = evaluate(model, X_val, y_val)
    return metrics["val_auprc"]


def train_xgboost(splits: dict, n_trials: int = 30) -> xgb.XGBClassifier:
    """Tune and train XGBoost, log best model to MLflow."""
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    # Optuna tuning
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_val, y_val),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params = study.best_params
    best_params.update(
        {
            "random_state": 42,
            "eval_metric": "aucpr",
            "use_label_encoder": False,
        }
    )

    # Retrain best model
    model = xgb.XGBClassifier(**best_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # Log to MLflow
    with mlflow.start_run(run_name="xgboost_best"):
        mlflow.log_params(best_params)

        val_metrics = evaluate(model, X_val, y_val, prefix="val")
        test_metrics = evaluate(model, X_test, y_test, prefix="test")
        mlflow.log_metrics({**val_metrics, **test_metrics})

        mlflow.xgboost.log_model(model, "model")

        print("\n=== XGBoost Results ===")
        print(f"Best AUPRC: {study.best_value:.4f}")
        print(f"Test metrics: {test_metrics}")
        print(
            classification_report(
                y_test, model.predict(X_test), target_names=["legit", "fraud"]
            )
        )

    return model
