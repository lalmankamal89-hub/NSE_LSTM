# NIFTY 50 Forecasting with LSTM + Multi-Head Attention

Beginner-friendly Python project that downloads approximately 10 years of
NIFTY 50 daily history (`^NSEI`), trains an LSTM + Multi-Head Attention model,
evaluates it chronologically, runs a one-step walk-forward backtest, and
provides a Streamlit dashboard for a five-session forecast.

## 1. Requirements

- Python 3.10 or 3.11 recommended
- Internet connection for Yahoo Finance data download
- 8 GB RAM recommended; CPU training is possible but may take time
- TensorFlow-supported operating system / Python combination

## 2. Install

Open a terminal in this project folder.

### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Train the model

```bash
python train.py
```

The first run downloads data from Yahoo Finance and caches it in
`outputs/nifty50_history.csv`. Training creates:

- `models/nifty50_lstm_attention.keras`
- `models/preprocessing.joblib`
- `outputs/model_metrics.json`
- `outputs/backtest_predictions.csv`
- `outputs/training_loss.png`
- `outputs/test_predictions.png`

To refresh downloaded data, run:

```bash
python -c "from train import main; main(refresh_data=True)"
```

## 4. Run the walk-forward backtest

```bash
python backtest.py
```

This evaluates one-step-ahead predictions at chronological test origins and
compares them with a naive forecast (tomorrow equals today's close). It saves
`outputs/walk_forward_backtest.csv`.

## 5. Launch the dashboard

```bash
streamlit run app.py
```

Streamlit will print a local URL, normally http://localhost:8501.

The dashboard shows recent historical prices, the next five model outputs,
evaluation metrics, and available backtest results.

## 6. Understanding the metrics

- MAE: average absolute prediction error in index points.
- RMSE: square-root mean squared error; penalizes large errors more.
- MAPE: average absolute percentage error.
- Directional accuracy: percentage of one-day test predictions that correctly
  identify up/down/unchanged direction versus the prior close.

Always compare the model with the naive baseline. A lower error than the
baseline is more meaningful than a high training score.

## 7. Important methodological notes

- Data is split chronologically, not randomly.
- Scalers are fitted only on the training period.
- Input features use current and past data only.
- Five-day targets overlap. `train.py` reports metrics separately by horizon.
- `backtest.py` tests one-step forecasts over the held-out period. It uses a
  fixed trained model and fixed training scaler; it is not a periodic
  retraining simulation.
- Future business-day labels are estimates. The dashboard does not have an
  official NSE holiday calendar.
- Yahoo Finance is a convenient learning data source, not an exchange-grade
  feed. Verify licensing, completeness and adjustments before research or
  commercial use.

## 8. Troubleshooting

### TensorFlow installation fails
Use Python 3.10 or 3.11 in a fresh virtual environment and follow the official
TensorFlow installation instructions for your operating system.

### No data downloaded
Check internet access, retry later, and confirm Yahoo Finance currently serves
the `^NSEI` symbol. The project caches successful downloads locally.

### Dashboard says model files are missing
Run `python train.py` successfully before starting Streamlit.

### Training is slow
Reduce `EPOCHS` in `config.py` to 20 for a quick smoke test. Do not treat a
short smoke-test run as a final model.

## 9. Disclaimer

This is an educational forecasting example, not financial advice or a trading
system. No accuracy level is guaranteed. Validate against baselines and
paper-trade before considering any real-world use. Past prices do not
reliably predict future returns.
