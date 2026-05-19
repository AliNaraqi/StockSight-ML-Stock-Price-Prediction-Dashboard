# StockSight — ML Stock Price Prediction Dashboard

A stock market dashboard that fetches live data with yfinance, runs predictions with Prophet and/or LSTM, and displays charts in an interactive Plotly Dash UI.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Dash](https://img.shields.io/badge/Dash-2.17-informational?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange?style=flat-square)
![Prophet](https://img.shields.io/badge/Prophet-1.1-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## Features

| Feature | Details |
|---|---|
| Live data | OHLCV prices via yfinance for any ticker |
| Candlestick chart | SMA-20/50, EMA-20, Bollinger Bands, volume bars |
| RSI oscillator | 14-period RSI with overbought/oversold zones |
| Prophet model | Fast time-series forecast with 95% confidence interval |
| LSTM model | 2-layer LSTM with dropout for non-linear patterns |
| Model comparison | Side-by-side MAE, RMSE, and MAPE bar chart |
| Interactive controls | Ticker, period, model choice, forecast horizon slider |
| Dark UI | Terminal-style dark theme with IBM Plex Mono |

---

## Project structure

```
stock-dashboard/
├── app.py                  Dash app, layout and callbacks
├── requirements.txt        Python dependencies
├── venv/                   Virtual environment (created locally)
├── models/
│   ├── lstm_model.py       LSTM training and forecasting
│   └── prophet_model.py    Prophet training and forecasting
└── utils/
    ├── data.py             yfinance fetching and technical indicators
    └── charts.py           Plotly figure builders (shared theme)
```

---

## Quick start

### 1. Enter the project folder

```bash
cd stock-dashboard
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Note: Prophet uses CmdStan through cmdstanpy. The first Prophet run may install CmdStan automatically (about 5 minutes). If you see a stan_backend error, run:

```bash
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```

yfinance 0.2.54 or newer is required for reliable Yahoo Finance data.

### 4. Run the app

```bash
python app.py
```

Wait until the terminal shows:

```text
Dash is running on http://0.0.0.0:8050/
```

The first start can take 1–2 minutes while TensorFlow loads.

### 5. View the dashboard

Open a browser and go to:

http://localhost:8050

In the sidebar:

1. Enter a ticker (for example AAPL) or click a preset tag.
2. Choose history period, model (Prophet, LSTM, or Both), and forecast horizon.
3. Click RUN PREDICTION.

Charts and metrics appear in the browser. The terminal only shows server logs and errors.

To stop the server, press Ctrl+C in the terminal.

---

## How it works

### Data pipeline

```
yfinance.Ticker(ticker)
       │
       ▼
OHLCV DataFrame (daily)
       │
       ├── Technical indicators (SMA, EMA, Bollinger Bands, RSI)
       │
       └── Model training (Prophet or LSTM)
```

### LSTM architecture

```
Input (60 timesteps, 1 feature)
  └── LSTM(64, return_sequences=True)
  └── Dropout(0.2)
  └── LSTM(64)
  └── Dropout(0.2)
  └── Dense(32)
  └── Dense(1)   predicted close price
```

- 80/20 train-test split
- MinMaxScaler normalisation
- EarlyStopping on val_loss (patience 5)

### Prophet configuration

- Weekly and yearly seasonality
- changepoint_prior_scale=0.05 (conservative trend changes)
- 95% confidence interval on forecast

---

## Metrics

| Metric | Formula | Meaning |
|---|---|---|
| MAE | mean of absolute(actual − pred) | Average dollar error |
| RMSE | square root of mean squared error | Penalises large errors |
| MAPE | mean of absolute percent error | Scale-independent percentage error |

---


## Possible extensions

- Add more models: XGBoost, ARIMA, N-BEATS
- Portfolio view (multiple tickers side by side)
- News sentiment integration (FinBERT)
- Backtesting engine with buy/sell signals
- Email or Slack alerts when forecast crosses a threshold
- Docker and CI/CD pipeline

---

## License

MIT
