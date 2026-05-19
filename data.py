import yfinance as yf
import pandas as pd
import numpy as np


def fetch_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a given ticker using yfinance.
    Returns a clean DataFrame with DatetimeIndex.
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)

    if df.empty:
        raise ValueError(f"No data found for ticker: {ticker}")

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.dropna(inplace=True)
    return df


def get_stock_info(ticker: str) -> dict:
    """Fetch company metadata for display in the dashboard."""
    stock = yf.Ticker(ticker)
    info = stock.info
    return {
        "name": info.get("longName", ticker),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "market_cap": info.get("marketCap", None),
        "currency": info.get("currency", "USD"),
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice", None),
        "52w_high": info.get("fiftyTwoWeekHigh", None),
        "52w_low": info.get("fiftyTwoWeekLow", None),
    }


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add SMA, EMA, RSI, and Bollinger Bands to the DataFrame."""
    df = df.copy()

    # Simple Moving Averages
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()

    # Exponential Moving Average
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # Bollinger Bands
    rolling_std = df["Close"].rolling(window=20).std()
    df["BB_Upper"] = df["SMA_20"] + (rolling_std * 2)
    df["BB_Lower"] = df["SMA_20"] - (rolling_std * 2)

    # RSI (14-period)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    return df


def format_market_cap(value: float) -> str:
    """Human-readable market cap."""
    if value is None:
        return "N/A"
    if value >= 1e12:
        return f"${value / 1e12:.2f}T"
    if value >= 1e9:
        return f"${value / 1e9:.2f}B"
    if value >= 1e6:
        return f"${value / 1e6:.2f}M"
    return f"${value:,.0f}"
