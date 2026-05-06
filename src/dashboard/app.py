"""Streamlit monitoring dashboard for fraud detection system."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.preprocess import preprocess_pipeline
from src.data.split import chrono_split
from src.monitoring.drift import detect_drift

st.set_page_config(page_title="Fraud Detection Monitor", layout="wide")
st.title("Fraud Detection — Monitoring Dashboard")


@st.cache_data
def load_data():
    df, feature_cols, scaler = preprocess_pipeline()
    splits = chrono_split(df, feature_cols)
    return df, feature_cols, scaler, splits


@st.cache_resource
def load_model():
    model_path = Path("models/xgboost_model.joblib")
    if model_path.exists():
        return joblib.load(model_path)
    return None


df, feature_cols, scaler, splits = load_data()
model = load_model()

tab1, tab2, tab3 = st.tabs(["Live Predictions", "Model Performance", "Drift Monitor"])

# ── Tab 1: Live Predictions ──
with tab1:
    st.header("Transaction Scorer")
    col1, col2 = st.columns([1, 2])

    with col1:
        time_val = st.number_input("Time (seconds)", value=100.0)
        amount_val = st.number_input("Amount ($)", value=25.50)
        st.caption(
            "V1–V28 are PCA components. Use sliders to simulate different profiles."
        )
        v14 = st.slider("V14 (most predictive)", -20.0, 10.0, 0.0)
        v17 = st.slider("V17", -25.0, 10.0, 0.0)
        v12 = st.slider("V12", -18.0, 8.0, 0.0)
        v10 = st.slider("V10", -24.0, 23.0, 0.0)

    with col2:
        if model is not None:
            from src.data.preprocess import engineer_features

            row = pd.DataFrame(
                [
                    {
                        "Time": time_val,
                        "Amount": amount_val,
                        **{f"V{i}": 0.0 for i in range(1, 29)},
                        "V14": v14,
                        "V17": v17,
                        "V12": v12,
                        "V10": v10,
                        "Class": 0,
                    }
                ]
            )
            row = engineer_features(row)
            X = row[feature_cols].values
            prob = float(model.predict_proba(X)[0, 1])

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    title={"text": "Fraud Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "darkred" if prob >= 0.5 else "darkgreen"},
                        "steps": [
                            {"range": [0, 30], "color": "#d4edda"},
                            {"range": [30, 60], "color": "#fff3cd"},
                            {"range": [60, 100], "color": "#f8d7da"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 4},
                            "thickness": 0.75,
                            "value": 50,
                        },
                    },
                )
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

            if prob >= 0.5:
                st.error(
                    f"⚠ FRAUD DETECTED — confidence: {'high' if prob >= 0.8 else 'medium'}"
                )
            else:
                st.success("✓ Transaction appears legitimate")
        else:
            st.warning("Model not found. Run `python src/save_model.py` first.")

# ── Tab 2: Model Performance ──
with tab2:
    st.header("Test Set Performance")

    if model is not None:
        X_test, y_test = splits["X_test"], splits["y_test"]
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        # Metrics row
        from sklearn.metrics import (
            average_precision_score,
            f1_score,
            precision_score,
            recall_score,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
        m2.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
        m3.metric("F1 Score", f"{f1_score(y_test, y_pred):.3f}")
        m4.metric("AUPRC", f"{average_precision_score(y_test, y_prob):.3f}")

        col1, col2 = st.columns(2)

        # Precision-Recall curve
        with col1:
            from sklearn.metrics import precision_recall_curve

            prec, rec, thresholds = precision_recall_curve(y_test, y_prob)
            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Scatter(
                    x=rec,
                    y=prec,
                    mode="lines",
                    name="PR Curve",
                    line=dict(color="#1f77b4", width=2),
                )
            )
            fig_pr.update_layout(
                title="Precision-Recall Curve",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=400,
            )
            st.plotly_chart(fig_pr, use_container_width=True)

        # Score distribution
        with col2:
            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Histogram(
                    x=y_prob[y_test == 0],
                    name="Legit",
                    opacity=0.7,
                    marker_color="#2ecc71",
                    nbinsx=50,
                )
            )
            fig_dist.add_trace(
                go.Histogram(
                    x=y_prob[y_test == 1],
                    name="Fraud",
                    opacity=0.7,
                    marker_color="#e74c3c",
                    nbinsx=50,
                )
            )
            fig_dist.update_layout(
                title="Score Distribution",
                xaxis_title="Fraud Probability",
                yaxis_title="Count",
                barmode="overlay",
                height=400,
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        # Feature importance
        st.subheader("Top 15 Feature Importances")
        importance = model.feature_importances_
        feat_imp = (
            pd.DataFrame({"feature": feature_cols, "importance": importance})
            .sort_values("importance", ascending=True)
            .tail(15)
        )

        fig_imp = px.bar(
            feat_imp,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Reds",
        )
        fig_imp.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig_imp, use_container_width=True)

# ── Tab 3: Drift Monitor ──
with tab3:
    st.header("Feature Drift Detection")

    n_windows = st.slider("Number of time windows", 3, 10, 5)
    X_train = splits["X_train"]
    X_test = splits["X_test"]
    window_size = len(X_test) // n_windows

    drift_data = []
    for i in range(n_windows):
        start = i * window_size
        end = start + window_size if i < n_windows - 1 else len(X_test)
        window = X_test[start:end]
        report = detect_drift(X_train, window, feature_cols)
        drift_data.append(
            {
                "Window": i + 1,
                "Drifted Features": report["drifted_count"],
                "Drift Fraction": report["drift_fraction"],
                "Alert": "🔴" if report["alert"] else "🟢",
            }
        )

    drift_df = pd.DataFrame(drift_data)

    # Summary metrics
    alerts = sum(1 for d in drift_data if d["Alert"] == "🔴")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Windows", n_windows)
    c2.metric("Alerts Triggered", alerts)
    c3.metric("Alert Rate", f"{alerts/n_windows:.0%}")

    # Drift over time chart
    fig_drift = go.Figure()
    fig_drift.add_trace(
        go.Bar(
            x=drift_df["Window"],
            y=drift_df["Drift Fraction"],
            marker_color=[
                "#e74c3c" if a == "🔴" else "#2ecc71" for a in drift_df["Alert"]
            ],
            text=[f"{d:.0%}" for d in drift_df["Drift Fraction"]],
            textposition="outside",
        )
    )
    fig_drift.add_hline(
        y=0.2,
        line_dash="dash",
        line_color="orange",
        annotation_text="Alert Threshold (20%)",
    )
    fig_drift.update_layout(
        title="Feature Drift by Time Window",
        xaxis_title="Window",
        yaxis_title="Fraction of Features Drifted",
        height=400,
        yaxis_range=[0, 1.1],
    )
    st.plotly_chart(fig_drift, use_container_width=True)

    # Drift table
    st.dataframe(drift_df, use_container_width=True, hide_index=True)

    # Per-feature detail for selected window
    selected = st.selectbox("Inspect window", range(1, n_windows + 1))
    idx = selected - 1
    start = idx * window_size
    end = start + window_size if idx < n_windows - 1 else len(X_test)
    detail = detect_drift(X_train, X_test[start:end], feature_cols)

    detail_df = pd.DataFrame(detail["all_results"])
    detail_df = detail_df.sort_values("ks_statistic", ascending=False)
    detail_df["status"] = detail_df["drifted"].map(
        {True: "🔴 Drifted", False: "🟢 Stable"}
    )
    st.dataframe(
        detail_df[["feature", "ks_statistic", "p_value", "status"]],
        use_container_width=True,
        hide_index=True,
    )
