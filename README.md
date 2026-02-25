# Ghostly Leviathan — Gaussian Splat Stock Visualizer

A real-time 3D stock data visualizer that renders OHLCV market data as volumetric gaussian splats using Three.js and WebGL custom shaders. Each stock's price history becomes a living, breathing creature — dense where volume is high, stretched by volatility, colored by momentum, and lit by lightning strikes on volume surges. An XGBoost model trained on the fly produces a 30-day prediction layer that drifts alongside the historical data.

![AAPL with bloom off](screenshots/AAPL_bloom0.png)

---

## Gallery

All screenshots captured with bloom set to 0 to show raw volumetric detail.

| AAPL | TSLA |
|------|------|
| ![AAPL](screenshots/AAPL_bloom0.png) | ![TSLA](screenshots/TSLA_bloom0.png) |

| NVDA | BTC-USD |
|------|---------|
| ![NVDA](screenshots/NVDA_bloom0.png) | ![BTC-USD](screenshots/BTC-USD_bloom0.png) |

---

## Features

- **Gaussian Splat Rendering** — Thousands of instanced billboard quads with per-splat opacity, sharpness, and color, blended additively to form volumetric clouds
- **Curl Noise Flow** — Three layers of divergence-free noise (macro drift, medium turbulence, micro-jitter) animate the splats into organic, fluid motion
- **Breathing** — Slow rhythmic expansion/contraction gives the visualization a living pulse
- **Fresnel Rim Glow** — Billboard edges catch light like a wet, molten surface
- **Iridescence** — Digital oil-film color shift at splat edges
- **Lightning Bolts** — High-volume bars emit jagged electric bolts with branching, afterglow, and wavefront reveal during replay
- **Momentum Spirals** — Local peaks and troughs sprout curling spiral tendrils
- **Volume Surge Plumes** — When volume exceeds 2x its moving average, perpendicular smoke plumes billow outward
- **RSI Whiskers** — Thin filaments extend when RSI hits overbought/oversold territory
- **Gap Arcs** — Parabolic arcs bridge price gaps between bars
- **Replay Mode** — 45-second animated playback through the full history with per-bar reveal, sparkle flashes, and lightning strikes
- **XGBoost Predictions** — 30-day forecast layer rendered as dreamy, lower-confidence splats with confidence-interval boundaries
- **Real-Time Effect Sliders** — Adjustable bloom, opacity, splat scale, and auto-rotate speed

---

## Prerequisites

| Dependency | Version Tested | Purpose |
|---|---|---|
| **Node.js** | v22+ | Express server |
| **Python 3** | 3.12+ | Data fetching and ML predictions |
| **pip** | (bundled with Python) | Python package manager |

---

## Setup

### 1. Clone the repository

```bash
git clone git@github.com:mboard8070/guassian-stock-viz.git
cd guassian-stock-viz
```

### 2. Install Node.js dependencies

```bash
npm install
```

This installs Express (the only Node dependency).

### 3. Install Python dependencies

```bash
pip install yfinance xgboost scikit-learn pandas numpy
```

> **Note:** `requirements.txt` currently lists `yfinance` only. The prediction engine also requires `xgboost`, `scikit-learn`, `numpy`, and `pandas` (the latter is pulled in by yfinance, but listed here for completeness).

### 4. Start the server

```bash
npm start
```

The server starts on **port 3001** by default. You can override it:

```bash
PORT=8080 npm start
```

### 5. Open in a browser

Navigate to:

```
http://localhost:3001
```

Type a ticker symbol (e.g. `AAPL`, `TSLA`, `NVDA`, `BTC-USD`), pick an interval and period, then click **Summon**.

---

## Usage

### Controls

| Control | Description |
|---|---|
| **Ticker input** | Any valid Yahoo Finance symbol (stocks, ETFs, crypto like `BTC-USD`) |
| **Interval buttons** | `1m` `5m` `30m` `4H` `1D` — bar granularity |
| **Period dropdown** | `1 Day` through `5 Years` — historical range |
| **Summon** | Fetch data and render the visualization |
| **Replay** | Animated 45-second playback of the full history |
| **Mouse drag** | Orbit camera |
| **Scroll** | Zoom in/out |
| **Effects panel** | Bottom-right toggle — real-time visual tuning |

### Effects Sliders

Click **"Effects"** in the bottom-right corner to open the panel:

| Slider | Range | Default | What it does |
|---|---|---|---|
| **Bloom Strength** | 0 – 2 | 0.25 | Post-processing glow intensity |
| **Bloom Radius** | 0 – 2 | 0.40 | How far the glow spreads |
| **Bloom Threshold** | 0 – 1 | 0.30 | Minimum brightness to trigger bloom |
| **Opacity** | 0.1 – 3 | 1.00 | Global opacity multiplier (shader uniform) |
| **Splat Scale** | 0.2 – 3 | 1.00 | Global size multiplier (shader uniform) |
| **Auto-Rotate** | 0 – 2 | 0.30 | Camera auto-rotation speed |

Set all three bloom sliders to **0** to see the raw volumetric gaussian splats with no glow (as in the screenshots above).

### Axis Indicator

The small axis widget in the bottom-left corner shows orientation:
- **T** (red) — Time axis
- **P** (green) — Price axis
- **V** (blue) — Volume / Depth axis

---

## Architecture

```
Browser (Three.js + WebGL)
    |
    |  fetch /api/stock?ticker=AAPL&period=1y&interval=1d
    v
Express Server (server.js :3001)
    |
    |  execFile("python3", ["fetch_stock.py", ...])
    v
fetch_stock.py  ──>  yfinance  ──>  Yahoo Finance API
    |
    |  JSON { ticker, count, data: [{ date, open, high, low, close, volume }] }
    v
Browser builds gaussian splats from OHLCV data
    |
    |  parallel: fetch /api/predict?ticker=AAPL&days=30
    v
predict_stock.py  ──>  XGBoost  ──>  30-day forecast
    |
    |  JSON { predictions, model_r2, feature_importances, ... }
    v
Browser renders prediction layer as dreamy splats
```

### File Structure

```
gaussian-stock-viz/
  server.js           Express server — static files + two API endpoints
  fetch_stock.py      Yahoo Finance data fetcher (supports 1m–1d intervals, 4h resampling)
  predict_stock.py    XGBoost prediction engine (11 features, iterative forecast)
  package.json        Node.js manifest (express)
  requirements.txt    Python dependencies
  public/
    index.html        UI shell — ticker controls, interval buttons, effects panel
    app.js            Three.js app — shaders, splat generation, bloom, replay, sliders
    style.css         Dark monospace styling for all UI elements
  screenshots/
    AAPL_bloom0.png   Apple — bloom off
    TSLA_bloom0.png   Tesla — bloom off
    NVDA_bloom0.png   NVIDIA — bloom off
    BTC-USD_bloom0.png Bitcoin — bloom off
```

### Visualization Pipeline

Each stock bar generates multiple passes of splats:

1. **Dense body volume** — Core OHLC cloud, density weighted by volume and volatility
2. **Membrane edges** — Sharp thin splats along high/low/open/close boundaries
3. **Wick jets** — Directional sprays for upper and lower wicks; outlier radial bursts
4. **Ambient fog** — Large, soft splats forming an atmospheric envelope
5. **Momentum spirals** — Tentacle-like curls at local peaks and troughs
6. **Volume surge plumes** — Perpendicular smoke when volume > 2x moving average
7. **RSI whiskers** — Filaments at overbought (>70) and oversold (<30) levels
8. **Gap arcs** — Parabolic arcs bridging price gaps between consecutive bars
9. **Connective tissue** — Bridge splats between adjacent bars
10. **Lightning bolts** — Jagged electric bolts on top-25% volume bars with branching and flash nodes

### Shader Uniforms

| Uniform | Shader | Description |
|---|---|---|
| `uTime` | vertex | Drives curl noise, breathing, sparkle, and lightning animations |
| `uMaxBar` | vertex | Replay cutoff — hides splats beyond the current bar index |
| `uScaleMult` | vertex | Global splat size multiplier (from Splat Scale slider) |
| `uOpacityMult` | fragment | Global opacity multiplier (from Opacity slider) |

### Prediction Model

The XGBoost regressor trains on 11 features extracted from historical data:

| Feature | Description |
|---|---|
| `ret_1d` / `ret_2d` / `ret_5d` / `ret_10d` | Lagged returns |
| `rolling_vol` | Standard deviation of returns over 10-day window |
| `rolling_mean_ret` | Mean return over window |
| `volume_ratio` | Current volume / rolling average volume |
| `price_position` | Position within recent high-low range (0–1) |
| `body_ratio` | Candle body size vs. total wick range |
| `momentum` | Close vs. simple moving average |
| `volume_trend` | Recent volume vs. older volume |

Predictions are generated iteratively — each forecast day is appended to the rolling buffer to generate features for the next. Confidence decays over the horizon: `confidence = base_confidence / (1 + day * 0.15)`.

---

## API Reference

### `GET /api/stock`

Fetch historical OHLCV data.

| Parameter | Default | Description |
|---|---|---|
| `ticker` | `AAPL` | Yahoo Finance symbol |
| `period` | `1y` | `1d`, `5d`, `30d`, `60d`, `6mo`, `1y`, `2y`, `5y` |
| `interval` | `1d` | `1m`, `5m`, `30m`, `4h`, `1d` |

**Response:**
```json
{
  "ticker": "AAPL",
  "period": "1y",
  "interval": "1d",
  "count": 252,
  "data": [
    { "index": 0, "date": "2025-02-25", "open": 189.45, "high": 191.23, "low": 188.67, "close": 190.50, "volume": 45000000 }
  ]
}
```

### `GET /api/predict`

Train XGBoost and forecast.

| Parameter | Default | Description |
|---|---|---|
| `ticker` | `AAPL` | Yahoo Finance symbol |
| `period` | `2y` | Training data period |
| `days` | `30` | Forecast horizon |

**Response:**
```json
{
  "ticker": "AAPL",
  "forecast_days": 30,
  "last_close": 190.50,
  "model_r2": 0.1234,
  "base_confidence": 0.5617,
  "residual_std": 0.0123,
  "feature_importances": { "ret_1d": 0.15, "rolling_vol": 0.19, "..." : "..." },
  "predictions": [
    {
      "day": 1,
      "predicted_return": 0.005432,
      "predicted_close": 191.53,
      "predicted_high": 193.12,
      "predicted_low": 189.94,
      "predicted_volume": 42000000,
      "confidence": 0.6234,
      "upper_bound": 195.67,
      "lower_bound": 187.39
    }
  ]
}
```

---

## License

MIT
