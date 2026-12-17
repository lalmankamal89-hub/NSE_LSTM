"""Download, cache and prepare NIFTY 50 daily data."""
from pathlib import Path
import pandas as pd
import yfinance as yf
from config import TICKER, START_DATE, DATA_CACHE

def load_data(refresh=False):
    cache = Path(DATA_CACHE)
    cache.parent.mkdir(parents=True, exist_ok=True)

    if cache.exists() and not refresh:
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        df = yf.download(
            TICKER, start=START_DATE, auto_adjust=True,
            progress=False, multi_level_index=False
        )
        if df.empty:
            raise RuntimeError(
                "No market data received. Check your internet connection "
                "or try again later."
            )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index)
        df.index.name = "Date"
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in downloaded data: {missing}")

    df = df[required].copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df

def add_features(df):
    """Create causal features using only current/past observations."""
    x = df.copy()
    x["Return"] = x["Close"].pct_change()
    x["MA10"] = x["Close"].rolling(10).mean()
    x["MA20"] = x["Close"].rolling(20).mean()
    x["MA50"] = x["Close"].rolling(50).mean()

    delta = x["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    x["RSI"] = 100 - (100 / (1 + rs))
    x["Volatility20"] = x["Return"].rolling(20).std()

    # MACD-style momentum features
    ema12 = x["Close"].ewm(span=12, adjust=False).mean()
    ema26 = x["Close"].ewm(span=26, adjust=False).mean()
    x["MACD"] = ema12 - ema26
    x["MACD_Signal"] = x["MACD"].ewm(span=9, adjust=False).mean()

    return x.replace([float("inf"), -float("inf")], float("nan")).dropna()
