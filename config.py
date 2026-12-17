"""Central configuration for the NIFTY 50 forecasting project."""
TICKER = "^NSEI"
START_DATE = "2016-01-01"
LOOKBACK = 60
FORECAST_DAYS = 5
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
EPOCHS = 120
BATCH_SIZE = 32
LEARNING_RATE = 0.001
RANDOM_SEED = 42
DATA_CACHE = "outputs/nifty50_history.csv"
MODEL_PATH = "models/nifty50_lstm_attention.keras"
METRICS_PATH = "outputs/model_metrics.json"
FORECAST_PATH = "outputs/latest_forecast.csv"
BACKTEST_PATH = "outputs/backtest_predictions.csv"
