# Credit Card Fraud Detection System

End-to-end ML pipeline for detecting fraudulent credit card transactions, with model training, drift monitoring, REST API, and monitoring dashboard.

## Architecture

```
Transaction → Feature Engineering → Model Inference → Fraud Decision
                                         ↑
                              Drift Monitor → Retrain Trigger
```

**Components:**

- **Data Pipeline** — Feature engineering with rolling aggregates, cyclic time encoding, and chronological splitting
- **Models** — XGBoost (tuned via Optuna) and PyTorch neural net with focal loss for class imbalance
- **Drift Detection** — KS-test monitoring across time windows with configurable alert thresholds
- **REST API** — FastAPI endpoint for real-time inference with Pydantic validation
- **Dashboard** — Streamlit app with live scoring, performance metrics, and drift visualization
- **CI/CD** — GitHub Actions pipeline: lint → test → retrain (manual trigger)

## Results

| Model              | Precision | Recall | F1    | AUPRC |
| ------------------ | --------- | ------ | ----- | ----- |
| XGBoost            | 0.776     | 0.787  | 0.781 | 0.791 |
| FraudNet (PyTorch) | 0.726     | 0.813  | 0.767 | 0.811 |

Dataset: [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 492 fraudulent (0.17%).

## Quick Start

```bash
# Setup
python3.11 -m venv .venv && source .venv/bin/activate
make install

# Download dataset
# Place creditcard.csv in data/raw/

# Train models
make train

# Save model for serving
make save

# Run API
make api
# → http://localhost:8000/docs

# Run dashboard
make dashboard
# → http://localhost:8501

# Run tests
make test

# Run drift monitoring
make monitor
```

## Key Design Decisions

**Chronological splitting over random splitting.** Random splits leak future information into training, inflating metrics. Chronological splits simulate real deployment where the model only sees past data — this revealed meaningful distribution drift across time windows.

**Focal loss for class imbalance.** With only 0.17% fraud, standard cross-entropy lets the model coast by predicting "not fraud." Focal loss down-weights easy negatives and focuses learning on the hard, ambiguous cases — improving recall from ~0.65 to 0.81.

**KS-test drift detection.** Production models degrade silently. The Kolmogorov-Smirnov test provides a non-parametric way to detect when feature distributions shift. When >20% of features drift significantly, the system flags for retraining.

**Subprocess isolation for training.** XGBoost and PyTorch ship conflicting OpenMP runtimes. Training them in separate subprocesses avoids segfaults on macOS without compromising functionality.

## Tech Stack

Python, scikit-learn, XGBoost, PyTorch, Optuna, MLflow, FastAPI, Streamlit, Plotly, Docker, GitHub Actions

## Lessons Learned

1. **Class imbalance requires more than SMOTE.** Focal loss and scale_pos_weight outperformed oversampling on this dataset.
2. **Drift is real, even in static datasets.** Chronological splits revealed that later transactions have measurably different distributions — confirming why production models need monitoring.
3. **AUPRC > AUC-ROC for imbalanced data.** AUC-ROC can look great even when the model misses most fraud. AUPRC directly measures performance on the minority class.
4. **Library conflicts are a deployment concern.** The OpenMP collision between XGBoost and PyTorch is a real production issue that required architectural decisions (subprocess isolation, separate containers).
