"""Sequence building and forecasting metrics."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def make_sequences(X_scaled, y_scaled, lookback, horizon):
    xs, ys, target_end = [], [], []
    for end in range(lookback, len(X_scaled) - horizon + 1):
        xs.append(X_scaled[end-lookback:end])
        ys.append(y_scaled[end:end+horizon])
        target_end.append(end + horizon - 1)
    return np.asarray(xs), np.asarray(ys), np.asarray(target_end)

def regression_metrics(actual, predicted):
    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    nonzero = np.abs(actual) > 1e-8
    mape = np.mean(np.abs((actual[nonzero] - predicted[nonzero]) /
                          actual[nonzero])) * 100 if nonzero.any() else float("nan")
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE_percent": float(mape)}

def first_horizon_direction_accuracy(actual_1d, predicted_1d, previous_close):
    """Compare each one-step prediction with its own prior close."""
    actual_1d = np.asarray(actual_1d).reshape(-1)
    predicted_1d = np.asarray(predicted_1d).reshape(-1)
    previous_close = np.asarray(previous_close).reshape(-1)
    if len(actual_1d) == 0:
        return float("nan")
    actual_direction = np.sign(actual_1d - previous_close)
    predicted_direction = np.sign(predicted_1d - previous_close)
    return float(np.mean(actual_direction == predicted_direction) * 100)
