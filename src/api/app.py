"""FastAPI inference endpoint for fraud detection."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/xgboost_model.joblib")
SCALER_PATH = Path("models/scaler.joblib")
FEATURES_PATH = Path("models/feature_names.joblib")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run 'python src/save_model.py' first."
        )
    state["model"] = joblib.load(MODEL_PATH)
    state["scaler"] = joblib.load(SCALER_PATH)
    state["feature_names"] = joblib.load(FEATURES_PATH)
    yield
    state.clear()


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)


class Transaction(BaseModel):
    Time: float = Field(..., description="Seconds from first transaction")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    Amount: float = Field(..., description="Transaction amount")


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    confidence: str


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    from src.data.preprocess import engineer_features

    row = pd.DataFrame([tx.model_dump()])
    row["Class"] = 0
    row = engineer_features(row)

    feature_names = state["feature_names"]
    missing = [f for f in feature_names if f not in row.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")

    X = row[feature_names].values
    prob = float(state["model"].predict_proba(X)[0, 1])
    is_fraud = prob >= 0.5

    if prob >= 0.8:
        confidence = "high"
    elif prob >= 0.5:
        confidence = "medium"
    else:
        confidence = "low"

    return Prediction(
        fraud_probability=round(prob, 4),
        is_fraud=is_fraud,
        confidence=confidence,
    )
