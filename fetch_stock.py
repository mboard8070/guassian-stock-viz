#!/usr/bin/env python3
"""Fetch stock OHLCV data via yfinance and output as JSON."""

import sys
import json
import yfinance as yf
import pandas as pd


# yfinance interval limits: max period for each interval
INTERVAL_MAX_PERIOD = {
    "1m": "7d",
    "5m": "60d",
    "30m": "60d",
    "1h": "730d",
    "4h": "730d",   # fetched as 1h, resampled
    "1d": "10y",
}

# Default periods per interval (sensible defaults)
INTERVAL_DEFAULT_PERIOD = {
    "1m": "1d",
    "5m": "5d",
    "30m": "30d",
    "1h": "60d",
    "4h": "60d",
    "1d": "1y",
}


def resample_to_4h(df):
    """Resample 1h OHLCV data to 4h bars."""
    resampled = df.resample("4h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna()
    return resampled


def fetch_stock(ticker, period="1y", interval="1d"):
    """Fetch historical stock data and return as a list of dicts."""
    stock = yf.Ticker(ticker)

    # For 4h, fetch 1h and resample
    fetch_interval = "1h" if interval == "4h" else interval

    df = stock.history(period=period, interval=fetch_interval)

    if df.empty:
        return {"error": f"No data found for ticker '{ticker}' ({interval} / {period})"}

    if interval == "4h":
        df = resample_to_4h(df)
        if df.empty:
            return {"error": f"Resampling to 4h produced no data for '{ticker}'"}

    # Format timestamp based on interval
    is_intraday = interval in ("1m", "5m", "30m", "1h", "4h")

    records = []
    for i, (date, row) in enumerate(df.iterrows()):
        ts = date.strftime("%Y-%m-%d %H:%M") if is_intraday else date.strftime("%Y-%m-%d")
        records.append({
            "index": i,
            "date": ts,
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        })

    return {
        "ticker": ticker.upper(),
        "period": period,
        "interval": interval,
        "count": len(records),
        "data": records,
    }


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    period = sys.argv[2] if len(sys.argv) > 2 else "1y"
    interval = sys.argv[3] if len(sys.argv) > 3 else "1d"

    result = fetch_stock(ticker, period, interval)
    print(json.dumps(result))
