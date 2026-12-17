"""Streamlit dashboard for NIFTY 50 LSTM + Attention forecasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import tensorflow as tf
import joblib

from config import *
from data_loader import load_data, add_features

st.set_page_config(page_title="NIFTY 50 AI Forecast", page_icon="📈", layout="wide")
st.title("📈 NIFTY 50 Forecasting Dashboard")
st.caption("LSTM + Multi-Head Attention | Five-trading-session forecast | Research use only")

@st.cache_data(ttl=3600)
def get_history(refresh=False):
    return load_data(refresh=refresh)

@st.cache_resource
def get_model():
    return tf.keras.models.load_model(MODEL_PATH)

def load_artifacts():
    prep = joblib.load("models/preprocessing.joblib")
    model = get_model()
    return prep, model

with st.sidebar:
    st.header("Controls")
    refresh = st.button("Refresh market data")
    st.caption("Data source: Yahoo Finance (^NSEI)")
    st.caption("Forecast horizon: 5 sessions")

try:
    raw = get_history(refresh=refresh)
    df = add_features(raw)
except Exception as exc:
    st.error(f"Could not load market data: {exc}")
    st.stop()

latest = float(df["Close"].iloc[-1])
previous = float(df["Close"].iloc[-2])
change = latest - previous
change_pct = change / previous * 100

c1, c2, c3 = st.columns(3)
c1.metric("Latest NIFTY 50 close", f"{latest:,.2f}", f"{change:+,.2f} ({change_pct:+.2f}%)")
c2.metric("Latest data date", str(df.index[-1].date()))
c3.metric("Historical observations", f"{len(df):,}")

st.subheader("Historical NIFTY 50")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close", line=dict(width=1.5)))
fig.update_layout(height=420, xaxis_title="Date", yaxis_title="Index points",
                  hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Five-session forecast")
if not Path(MODEL_PATH).exists() or not Path("models/preprocessing.joblib").exists():
    st.warning("Model files are not present yet. Run `python train.py` first.")
else:
    try:
        prep, model = load_artifacts()
        feature_data = df[prep["features"]].values
        scaled = prep["x_scaler"].transform(feature_data)
        sequence = scaled[-prep["lookback"]:].reshape(
            1, prep["lookback"], len(prep["features"])
        )
        prediction = model.predict(sequence, verbose=0)
        if isinstance(prediction, dict):
            forecast_scaled = prediction["five_day_forecast"].reshape(-1, 1)
        else:
            forecast_scaled = prediction.reshape(-1, 1)
        forecast_values = prep["y_scaler"].inverse_transform(
            forecast_scaled
        ).reshape(-1)

        # Business days are an approximation; NSE holidays are not removed.
        forecast_dates = pd.bdate_range(
            df.index[-1] + pd.offsets.BDay(1),
            periods=prep["forecast_days"]
        )
        forecast = pd.DataFrame({
            "Forecast session": range(1, prep["forecast_days"] + 1),
            "Date (business-day estimate)": forecast_dates.date,
            "Predicted close": np.round(forecast_values, 2)
        })
        st.dataframe(forecast, use_container_width=True, hide_index=True)

        f = go.Figure()
        hist = df["Close"].tail(90)
        f.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Historical close"))
        f.add_trace(go.Scatter(x=forecast_dates, y=forecast_values,
                               name="Forecast", mode="lines+markers",
                               line=dict(dash="dash")))
        f.update_layout(height=420, yaxis_title="NIFTY 50 points",
                        xaxis_title="Date", hovermode="x unified")
        st.plotly_chart(f, use_container_width=True)

        Path("outputs").mkdir(exist_ok=True)
        forecast.to_csv(FORECAST_PATH, index=False)
        st.download_button(
            "Download forecast CSV",
            forecast.to_csv(index=False).encode("utf-8"),
            file_name="nifty50_five_day_forecast.csv",
            mime="text/csv"
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info("If preprocessing/model files are from an older run, rerun `python train.py`.")

st.subheader("Model evaluation")
if Path(METRICS_PATH).exists():
    metrics = json.loads(Path(METRICS_PATH).read_text())
    st.write(f"Evaluation data: {metrics.get('data_start')} to {metrics.get('data_end')}")
    st.write(f"Test sequences: {metrics.get('test_sequences')}")
    st.write("Day-wise test metrics (overlapping five-day forecast windows):")
    metric_df = pd.DataFrame(metrics.get("model_by_horizon", {})).T
    st.dataframe(metric_df, use_container_width=True)
    st.write("Naive baseline (predict each future close as the last known close):")
    baseline_df = pd.DataFrame(metrics.get("naive_baseline_by_horizon", {})).T
    st.dataframe(baseline_df, use_container_width=True)
    st.metric("Day-1 directional accuracy",
              f"{metrics.get('directional_accuracy_percent_day_1', float('nan')):.2f}%")
    if "direction_head_accuracy_percent_day_1" in metrics:
        st.metric("Day-1 direction-head accuracy",
                  f"{metrics['direction_head_accuracy_percent_day_1']:.2f}%")
else:
    st.info("Evaluation metrics will appear here after training.")

if Path("outputs/walk_forward_backtest.csv").exists():
    st.subheader("Walk-forward backtest")
    bt = pd.read_csv("outputs/walk_forward_backtest.csv", parse_dates=["target_date"])
    st.line_chart(bt.set_index("target_date")[["actual_close", "predicted_close", "naive_close"]])
    st.download_button(
        "Download backtest CSV",
        bt.to_csv(index=False).encode("utf-8"),
        file_name="nifty50_walk_forward_backtest.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Disclaimer: Educational research software, not investment advice. "
    "Forecasts are uncertain, may be inaccurate, and do not account for "
    "transaction costs, slippage, market gaps or all NSE holidays. "
    "Yahoo Finance data availability and terms may change."
)
