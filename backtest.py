"""Walk-forward one-day-ahead backtest using the trained model.

This script retrains no model at each step. It evaluates the already-trained
model over chronological test origins. For a production-grade walk-forward
study, retrain periodically using only data available at each origin.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from config import *
from data_loader import load_data, add_features
from utils import regression_metrics, first_horizon_direction_accuracy

def main():
    df = add_features(load_data())
    prep = joblib.load("models/preprocessing.joblib")
    model = tf.keras.models.load_model(MODEL_PATH)

    features = prep["features"]
    xs = prep["x_scaler"].transform(df[features].values)
    close = df["Close"].values
    lookback = prep["lookback"]

    # Match the chronological test segment used by train.py.
    n = len(df)
    test_start = int(n * (TRAIN_RATIO + VALIDATION_RATIO))
    rows = []
    for target_i in range(max(lookback, test_start), n):
        seq = xs[target_i-lookback:target_i].reshape(
            1, lookback, len(features)
        )
        pred_scaled = model.predict(seq, verbose=0)[0, 0]
        pred = prep["y_scaler"].inverse_transform([[pred_scaled]])[0, 0]
        rows.append({
            "origin_date": df.index[target_i-1],
            "target_date": df.index[target_i],
            "previous_close": close[target_i-1],
            "actual_close": close[target_i],
            "predicted_close": pred,
            "naive_close": close[target_i-1]
        })

    result = pd.DataFrame(rows)
    result.to_csv("outputs/walk_forward_backtest.csv", index=False)
    print("Model:", regression_metrics(result.actual_close, result.predicted_close))
    print("Naive:", regression_metrics(result.actual_close, result.naive_close))
    print("Model directional accuracy:",
          first_horizon_direction_accuracy(
              result.actual_close, result.predicted_close, result.previous_close
          ))
    print("Saved outputs/walk_forward_backtest.csv")

if __name__ == "__main__":
    main()
