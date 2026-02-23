#!/usr/bin/env python3
"""Train XGBoost on stock features and predict next N days."""

import sys
import json
import warnings
import numpy as np
import yfinance as yf
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def make_features(closes, highs, lows, volumes, window=10):
    """Build feature matrix from price/volume arrays."""
    n = len(closes)
    features = []
    for i in range(window, n):
        f = []
        # Lagged returns (1d, 2d, 5d, 10d)
        for lag in [1, 2, 5, min(10, window)]:
            if i >= lag:
                f.append((closes[i] - closes[i - lag]) / (closes[i - lag] or 1))
            else:
                f.append(0)

        # Rolling volatility (std of returns over window)
        rets = []
        for j in range(max(1, i - window + 1), i + 1):
            rets.append((closes[j] - closes[j - 1]) / (closes[j - 1] or 1))
        f.append(np.std(rets) if rets else 0)

        # Rolling mean return
        f.append(np.mean(rets) if rets else 0)

        # Volume ratio (current / rolling avg)
        vol_slice = volumes[max(0, i - window):i + 1]
        avg_vol = np.mean(vol_slice) if len(vol_slice) > 0 else 1
        f.append(volumes[i] / (avg_vol or 1))

        # Price position within recent range (0=at low, 1=at high)
        recent_high = max(highs[max(0, i - window):i + 1])
        recent_low = min(lows[max(0, i - window):i + 1])
        rng = recent_high - recent_low
        f.append((closes[i] - recent_low) / rng if rng > 0 else 0.5)

        # Candle body ratio
        body = abs(closes[i] - closes[max(0, i - 1)])
        wick = highs[i] - lows[i]
        f.append(body / wick if wick > 0 else 0)

        # Momentum: close vs SMA
        sma = np.mean(closes[max(0, i - window):i + 1])
        f.append((closes[i] - sma) / (sma or 1))

        # Volume trend
        if i >= 5:
            vol_recent = np.mean(volumes[i - 4:i + 1])
            vol_older = np.mean(volumes[max(0, i - 9):i - 4]) or 1
            f.append(vol_recent / vol_older)
        else:
            f.append(1.0)

        features.append(f)
    return np.array(features)


FEATURE_NAMES = [
    "ret_1d", "ret_2d", "ret_5d", "ret_10d",
    "rolling_vol", "rolling_mean_ret", "volume_ratio",
    "price_position", "body_ratio", "momentum", "volume_trend",
]


def predict_stock(ticker, period="2y", interval="1d", forecast_days=30):
    """Fetch data, train XGBoost, predict next N days."""
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)

    if df.empty or len(df) < 60:
        return {"error": f"Not enough data for '{ticker}' (need 60+ days)"}

    closes = df["Close"].values.astype(float)
    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    volumes = df["Volume"].values.astype(float)

    window = 10
    X = make_features(closes, highs, lows, volumes, window)

    # Target: next-day return
    returns_1d = []
    for i in range(window, len(closes)):
        if i + 1 < len(closes):
            returns_1d.append((closes[i + 1] - closes[i]) / (closes[i] or 1))
        else:
            returns_1d.append(0)
    y = np.array(returns_1d)

    # Use all but last point for training (last point has no real next-day)
    X_train = X[:-1]
    y_train = y[:-1]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        verbosity=0,
    )
    model.fit(X_train_scaled, y_train)

    # Training R² for confidence calibration
    train_preds = model.predict(X_train_scaled)
    ss_res = np.sum((y_train - train_preds) ** 2)
    ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    base_confidence = max(0.1, min(0.9, (r2 + 1) / 2))  # map R² to 0.1-0.9

    # Residual std for prediction intervals
    residual_std = np.std(y_train - train_preds)

    # Iteratively predict forward
    last_close = float(closes[-1])
    last_high = float(highs[-1])
    last_low = float(lows[-1])
    last_vol = float(volumes[-1])

    # Build a rolling buffer of recent data for feature generation
    recent_closes = list(closes[-(window + 5):])
    recent_highs = list(highs[-(window + 5):])
    recent_lows = list(lows[-(window + 5):])
    recent_volumes = list(volumes[-(window + 5):])

    predictions = []
    for day in range(forecast_days):
        # Generate features from recent buffer
        feat = make_features(
            np.array(recent_closes),
            np.array(recent_highs),
            np.array(recent_lows),
            np.array(recent_volumes),
            window,
        )
        if len(feat) == 0:
            break

        last_feat = feat[-1:]
        last_feat_scaled = scaler.transform(last_feat)
        pred_return = float(model.predict(last_feat_scaled)[0])

        # Confidence decays over forecast horizon
        horizon_decay = 1.0 / (1.0 + day * 0.15)
        confidence = base_confidence * horizon_decay

        pred_close = recent_closes[-1] * (1 + pred_return)
        # Estimated OHLC spread based on recent volatility
        recent_rets = []
        for j in range(1, min(window + 1, len(recent_closes))):
            recent_rets.append(abs(recent_closes[-j] - recent_closes[-j - 1 + len(recent_closes)]) if j < len(recent_closes) else 0)
        avg_range = np.mean([recent_highs[-k] - recent_lows[-k] for k in range(1, min(6, len(recent_highs) + 1))])

        pred_high = pred_close + avg_range * 0.5 * (1 + abs(pred_return) * 5)
        pred_low = pred_close - avg_range * 0.5 * (1 + abs(pred_return) * 5)
        pred_vol = np.mean(recent_volumes[-5:]) * (0.8 + abs(pred_return) * 10)

        predictions.append({
            "day": day + 1,
            "predicted_return": round(pred_return, 6),
            "predicted_close": round(pred_close, 2),
            "predicted_high": round(pred_high, 2),
            "predicted_low": round(pred_low, 2),
            "predicted_volume": round(float(pred_vol)),
            "confidence": round(confidence, 4),
            "upper_bound": round(pred_close * (1 + residual_std * 1.96), 2),
            "lower_bound": round(pred_close * (1 - residual_std * 1.96), 2),
        })

        # Append to rolling buffer for next iteration
        recent_closes.append(pred_close)
        recent_highs.append(pred_high)
        recent_lows.append(pred_low)
        recent_volumes.append(pred_vol)

    # Feature importances
    importances = dict(zip(FEATURE_NAMES, [round(float(x), 4) for x in model.feature_importances_]))

    return {
        "ticker": ticker.upper(),
        "forecast_days": len(predictions),
        "last_close": round(last_close, 2),
        "model_r2": round(float(r2), 4),
        "base_confidence": round(base_confidence, 4),
        "residual_std": round(float(residual_std), 6),
        "feature_importances": importances,
        "predictions": predictions,
    }


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    period = sys.argv[2] if len(sys.argv) > 2 else "2y"
    forecast = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    result = predict_stock(ticker, period, forecast_days=forecast)
    print(json.dumps(result))
