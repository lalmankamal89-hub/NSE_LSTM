"""Train, evaluate and save the NIFTY 50 LSTM-Attention model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

from config import *
from data_loader import load_data, add_features
from model import build_model
from utils import make_sequences, regression_metrics, first_horizon_direction_accuracy

def main(refresh_data=False):
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    raw = load_data(refresh=refresh_data)
    df = add_features(raw)

    feature_cols = [
        "Open", "High", "Low", "Close", "Volume", "Return",
        "MA10", "MA20", "MA50", "RSI", "Volatility20",
        "MACD", "MACD_Signal"
    ]
    X = df[feature_cols].values.astype("float64")
    y = df["Close"].values.reshape(-1, 1).astype("float64")

    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VALIDATION_RATIO))

    # Fit scalers on training rows only; avoid leakage.
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_scaler.fit(X[:train_end])
    y_scaler.fit(y[:train_end])

    Xs = x_scaler.transform(X)
    ys = y_scaler.transform(y).reshape(-1)

    X_seq, y_seq, target_end = make_sequences(
        Xs, ys, LOOKBACK, FORECAST_DAYS
    )
    target_start = target_end - FORECAST_DAYS + 1
    train_mask = target_end < train_end
    val_mask = (target_start >= train_end) & (target_end < val_end)
    test_mask = target_start >= val_end

    X_train, y_train = X_seq[train_mask], y_seq[train_mask]
    X_val, y_val = X_seq[val_mask], y_seq[val_mask]
    X_test, y_test = X_seq[test_mask], y_seq[test_mask]

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise RuntimeError("Not enough data for train/validation/test splits.")

    def direction_labels(sequence_target_ends):
        labels = np.empty((len(sequence_target_ends), FORECAST_DAYS), dtype="float32")
        close_values = df["Close"].values
        for row, target_end in enumerate(sequence_target_ends):
            for horizon in range(FORECAST_DAYS):
                target_index = target_end - FORECAST_DAYS + 1 + horizon
                labels[row, horizon] = float(
                    close_values[target_index] > close_values[target_index - 1]
                )
        return labels

    y_direction = direction_labels(target_end)
    y_direction_train = y_direction[train_mask]
    y_direction_val = y_direction[val_mask]
    y_direction_test = y_direction[test_mask]

    model = build_model(LOOKBACK, len(feature_cols), FORECAST_DAYS, LEARNING_RATE)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=12, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
        )
    ]

    history = model.fit(
        X_train,
        {
            "five_day_forecast": y_train,
            "direction_probability": y_direction_train
        },
        validation_data=(
            X_val,
            {
                "five_day_forecast": y_val,
                "direction_probability": y_direction_val
            }
        ),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        shuffle=False, callbacks=callbacks, verbose=1
    )

    predictions = model.predict(X_test, verbose=0)
    pred_scaled = predictions["five_day_forecast"]
    direction_probability = predictions["direction_probability"]
    actual = y_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)
    predicted = y_scaler.inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).reshape(pred_scaled.shape)

    # Evaluate each horizon separately; overlapping forecasts are not
    # flattened and treated as independent consecutive daily observations.
    horizon_metrics = {}
    for h in range(FORECAST_DAYS):
        horizon_metrics[f"day_{h+1}"] = regression_metrics(actual[:, h], predicted[:, h])

    # One-step direction score uses the close immediately before each target.
    test_rows = np.where(test_mask)[0]
    first_target_indices = target_start[test_mask]
    prior_close = df["Close"].values[first_target_indices - 1]
    direction = first_horizon_direction_accuracy(
        actual[:, 0], predicted[:, 0], prior_close
    )
    direction_head_accuracy = float(
        np.mean(
            (direction_probability[:, 0] >= 0.5)
            == y_direction_test[:, 0]
        ) * 100
    )
    direction_head_accuracy_by_horizon = {
        f"day_{h+1}": float(
            np.mean(
                (direction_probability[:, h] >= 0.5)
                == y_direction_test[:, h]
            ) * 100
        )
        for h in range(FORECAST_DAYS)
    }

    # Naive baseline: every future day equals the last observed close
    naive = []
    for idx in first_target_indices:
        naive.append([df["Close"].iloc[idx - 1]] * FORECAST_DAYS)
    naive = np.asarray(naive)
    baseline_metrics = {
        f"day_{h+1}": regression_metrics(actual[:, h], naive[:, h])
        for h in range(FORECAST_DAYS)
    }

    Path("models").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    # Save scalers and feature list for reproducible dashboard inference.
    import joblib
    joblib.dump(
        {"x_scaler": x_scaler, "y_scaler": y_scaler,
         "features": feature_cols, "lookback": LOOKBACK,
         "forecast_days": FORECAST_DAYS},
        "models/preprocessing.joblib"
    )

    metrics = {
        "ticker": TICKER,
        "data_start": str(df.index.min().date()),
        "data_end": str(df.index.max().date()),
        "rows": int(len(df)),
        "train_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_val)),
        "test_sequences": int(len(X_test)),
        "directional_accuracy_percent_day_1": direction,
        "direction_head_accuracy_percent_day_1": direction_head_accuracy,
        "direction_head_accuracy_by_horizon": direction_head_accuracy_by_horizon,
        "model_by_horizon": horizon_metrics,
        "naive_baseline_by_horizon": baseline_metrics
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save test predictions as long-form rows, one forecast origin per row.
    out = pd.DataFrame({
        "origin_date": df.index[first_target_indices - 1],
        "target_date_day1": df.index[first_target_indices],
        "actual_day1": actual[:, 0],
        "predicted_day1": predicted[:, 0],
        "naive_day1": naive[:, 0]
    })
    out.to_csv(BACKTEST_PATH, index=False)

    plt.figure(figsize=(12, 5))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.title("Training and validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/training_loss.png", dpi=150)
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(out["target_date_day1"], out["actual_day1"], label="Actual")
    plt.plot(out["target_date_day1"], out["predicted_day1"], label="LSTM + Attention")
    plt.plot(out["target_date_day1"], out["naive_day1"], label="Naive baseline", alpha=.7)
    plt.title("Out-of-sample one-day-ahead forecasts")
    plt.xlabel("Date")
    plt.ylabel("NIFTY 50 close")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/test_predictions.png", dpi=150)
    plt.close()

    print(json.dumps(metrics, indent=2))
    print("\nModel, preprocessing objects, metrics and charts saved.")

if __name__ == "__main__":
    main()
