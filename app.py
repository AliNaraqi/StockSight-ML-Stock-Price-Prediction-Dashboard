"""
Stock Price Prediction Dashboard
=================================
Run with:  python app.py
Then open: http://localhost:8050
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

from utils.data import fetch_stock_data, get_stock_info, compute_technical_indicators, format_market_cap
from utils.charts import candlestick_chart, prediction_chart, rsi_chart, metrics_bar_chart, THEME
from models.lstm_model import train_lstm
from models.prophet_model import train_prophet

# ── App Init ─────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=IBM+Plex+Sans:wght@300;400;500&display=swap",
    ],
    title="StockSight — ML Prediction Dashboard",
    suppress_callback_exceptions=True,
)
server = app.server  # for deployment (gunicorn)

# ── Styles ────────────────────────────────────────────────────────────────────
COLORS = THEME
S = {
    "app": {
        "backgroundColor": COLORS["bg"],
        "minHeight": "100vh",
        "fontFamily": "'IBM Plex Mono', monospace",
        "color": COLORS["text"],
    },
    "sidebar": {
        "backgroundColor": COLORS["surface"],
        "borderRight": f"1px solid {COLORS['border']}",
        "padding": "24px 20px",
        "minHeight": "100vh",
    },
    "main": {
        "padding": "24px 28px",
        "backgroundColor": COLORS["bg"],
    },
    "card": {
        "backgroundColor": COLORS["surface"],
        "border": f"1px solid {COLORS['border']}",
        "borderRadius": "8px",
        "padding": "16px",
        "marginBottom": "16px",
    },
    "metric_card": {
        "backgroundColor": COLORS["bg"],
        "border": f"1px solid {COLORS['border']}",
        "borderRadius": "6px",
        "padding": "12px 16px",
        "textAlign": "center",
        "flex": "1",
    },
    "label": {
        "fontSize": "10px",
        "color": COLORS["muted"],
        "letterSpacing": "0.08em",
        "textTransform": "uppercase",
        "marginBottom": "4px",
    },
    "value": {
        "fontSize": "18px",
        "fontWeight": "500",
        "color": COLORS["text"],
    },
    "section_title": {
        "fontSize": "11px",
        "color": COLORS["muted"],
        "letterSpacing": "0.1em",
        "textTransform": "uppercase",
        "marginBottom": "10px",
        "marginTop": "0",
    },
    "input": {
        "backgroundColor": COLORS["bg"],
        "border": f"1px solid {COLORS['border']}",
        "borderRadius": "4px",
        "color": COLORS["text"],
        "fontFamily": "'IBM Plex Mono', monospace",
        "fontSize": "13px",
        "padding": "8px 10px",
        "width": "100%",
    },
    "btn_primary": {
        "backgroundColor": COLORS["accent"],
        "border": "none",
        "borderRadius": "4px",
        "color": "#0D1117",
        "fontFamily": "'IBM Plex Mono', monospace",
        "fontWeight": "500",
        "fontSize": "12px",
        "padding": "9px 0",
        "width": "100%",
        "cursor": "pointer",
        "letterSpacing": "0.05em",
        "marginTop": "6px",
    },
    "tag": {
        "display": "inline-block",
        "backgroundColor": "rgba(88,166,255,0.12)",
        "border": f"1px solid {COLORS['accent']}",
        "borderRadius": "3px",
        "color": COLORS["accent"],
        "fontSize": "10px",
        "padding": "2px 7px",
        "marginRight": "6px",
        "marginBottom": "4px",
    },
}

POPULAR_TICKERS = ["AAPL", "TSLA", "GOOGL", "MSFT", "AMZN", "NVDA", "META", "NFLX"]
PERIODS = [("6 months", "6mo"), ("1 year", "1y"), ("2 years", "2y"), ("5 years", "5y")]

# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div(style=S["app"], children=[

    dbc.Row(style={"margin": "0"}, children=[

        # ── Sidebar ──────────────────────────────────────────────────────────
        dbc.Col(width=3, style=S["sidebar"], children=[

            html.Div([
                html.Span("◈ ", style={"color": COLORS["accent"]}),
                html.Span("StockSight", style={"fontWeight": "600", "fontSize": "15px"}),
            ], style={"marginBottom": "6px"}),
            html.P("ML Price Prediction Dashboard", style={
                "fontSize": "10px", "color": COLORS["muted"], "marginBottom": "28px",
                "letterSpacing": "0.05em",
            }),

            html.P("TICKER", style=S["section_title"]),
            dcc.Input(
                id="ticker-input",
                value="AAPL",
                debounce=False,
                placeholder="e.g. AAPL",
                style=S["input"],
            ),
            html.Div([
                html.Span(t, id={"type": "ticker-tag", "index": t},
                          style={**S["tag"], "cursor": "pointer"})
                for t in POPULAR_TICKERS
            ], style={"marginTop": "8px", "marginBottom": "20px"}),

            html.P("HISTORY PERIOD", style=S["section_title"]),
            dcc.Dropdown(
                id="period-dropdown",
                options=[{"label": l, "value": v} for l, v in PERIODS],
                value="2y",
                clearable=False,
                style={"fontSize": "12px"},
            ),
            html.Div(style={"marginBottom": "20px"}),

            html.P("MODEL", style=S["section_title"]),
            dcc.RadioItems(
                id="model-radio",
                options=[
                    {"label": " Prophet (fast, interpretable)", "value": "prophet"},
                    {"label": " LSTM  (deep learning)", "value": "lstm"},
                    {"label": " Both  (compare)", "value": "both"},
                ],
                value="prophet",
                labelStyle={"display": "block", "fontSize": "12px",
                            "marginBottom": "8px", "cursor": "pointer"},
                inputStyle={"marginRight": "6px", "accentColor": COLORS["accent"]},
            ),
            html.Div(style={"marginBottom": "20px"}),

            html.P("FORECAST HORIZON", style=S["section_title"]),
            dcc.Slider(
                id="forecast-slider",
                min=7, max=90, step=7, value=30,
                marks={7: "1w", 30: "1m", 60: "2m", 90: "3m"},
                tooltip={"placement": "bottom", "always_visible": True},
            ),
            html.Div(style={"marginBottom": "24px"}),

            html.Button("▶  RUN PREDICTION", id="run-btn", n_clicks=0, style=S["btn_primary"]),

            # Status area
            html.Div(id="status-msg", style={
                "marginTop": "16px", "fontSize": "11px",
                "color": COLORS["muted"], "minHeight": "30px",
            }),

            # Stored data
            dcc.Store(id="store-results"),
            dcc.Store(id="store-info"),
        ]),

        # ── Main Panel ───────────────────────────────────────────────────────
        dbc.Col(width=9, style=S["main"], children=[

            # Header row with company info metrics
            html.Div(id="header-metrics", style={"marginBottom": "20px"}),

            # Price chart
            html.Div(style=S["card"], children=[
                dcc.Graph(id="candlestick-graph", config={"displayModeBar": False}),
            ]),

            # RSI
            html.Div(style=S["card"], children=[
                dcc.Graph(id="rsi-graph", config={"displayModeBar": False}),
            ]),

            # Prediction chart(s)
            html.Div(id="prediction-section"),

            # Metrics comparison (only when both models)
            html.Div(id="metrics-section"),
        ]),
    ]),
])


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("ticker-input", "value"),
    [Input({"type": "ticker-tag", "index": t}, "n_clicks") for t in POPULAR_TICKERS],
    prevent_initial_call=True,
)
def update_ticker_from_tag(*args):
    ctx = callback_context
    if not ctx.triggered:
        return dash.no_update
    prop_id = ctx.triggered[0]["prop_id"]
    ticker = prop_id.split('"index":"')[1].split('"')[0]
    return ticker


@app.callback(
    [
        Output("candlestick-graph", "figure"),
        Output("rsi-graph", "figure"),
        Output("header-metrics", "children"),
        Output("prediction-section", "children"),
        Output("metrics-section", "children"),
        Output("status-msg", "children"),
        Output("store-results", "data"),
    ],
    Input("run-btn", "n_clicks"),
    State("ticker-input", "value"),
    State("period-dropdown", "value"),
    State("model-radio", "value"),
    State("forecast-slider", "value"),
    prevent_initial_call=False,
)
def run_prediction(n_clicks, ticker, period, model_choice, forecast_days):
    ticker = (ticker or "AAPL").upper().strip()
    empty_fig = go.Figure().update_layout(
        paper_bgcolor=THEME["bg"], plot_bgcolor=THEME["bg"],
        font=dict(color=THEME["text"]),
    )

    try:
        df = fetch_stock_data(ticker, period)
        info = get_stock_info(ticker)
        df = compute_technical_indicators(df)
    except Exception as e:
        return empty_fig, empty_fig, [], [], [], f"⚠ {e}", {}

    # Price + RSI charts
    price_fig = candlestick_chart(df, ticker)
    rsi_fig = rsi_chart(df)

    # Header metrics
    change = ((df["Close"].iloc[-1] - df["Close"].iloc[-2]) / df["Close"].iloc[-2]) * 100
    change_color = THEME["green"] if change >= 0 else THEME["red"]
    change_sign = "+" if change >= 0 else ""

    def metric(label, value):
        return html.Div(style=S["metric_card"], children=[
            html.P(label, style=S["label"]),
            html.P(value, style=S["value"]),
        ])

    header = html.Div([
        html.Div([
            html.Span(info["name"], style={"fontWeight": "500", "fontSize": "16px"}),
            html.Span(f" · {ticker}", style={"color": COLORS["muted"], "fontSize": "12px"}),
            html.Br(),
            html.Span(info.get("sector", ""), style={"fontSize": "10px", "color": COLORS["muted"]}),
        ], style={"marginBottom": "14px"}),
        html.Div(style={"display": "flex", "gap": "10px", "flexWrap": "wrap"}, children=[
            metric("Last Close", f"${df['Close'].iloc[-1]:.2f}"),
            metric("1-Day Change", html.Span(
                f"{change_sign}{change:.2f}%",
                style={"color": change_color, "fontSize": "18px", "fontWeight": "500"},
            )),
            metric("52W High", f"${info['52w_high']:.2f}" if info["52w_high"] else "N/A"),
            metric("52W Low", f"${info['52w_low']:.2f}" if info["52w_low"] else "N/A"),
            metric("Mkt Cap", format_market_cap(info["market_cap"])),
        ]),
    ])

    # Model training
    models_to_run = (["prophet", "lstm"] if model_choice == "both"
                     else [model_choice])
    results = {}
    for m in models_to_run:
        try:
            if m == "lstm":
                results["LSTM"] = train_lstm(df, forecast_days=forecast_days)
            else:
                results["Prophet"] = train_prophet(df, forecast_days=forecast_days)
        except Exception as e:
            results[m.upper()] = {"error": str(e)}

    # Prediction chart section
    pred_cards = []
    for name, res in results.items():
        if "error" in res:
            pred_cards.append(html.Div(
                f"⚠ {name} failed: {res['error']}",
                style={**S["card"], "color": COLORS["red"], "fontSize": "12px"},
            ))
            continue
        fig = prediction_chart(res, ticker, name)
        mae_str = f"MAE: {res['mae']:.2f}  |  RMSE: {res['rmse']:.2f}  |  MAPE: {res['mape']:.2f}%"
        pred_cards.append(html.Div(style=S["card"], children=[
            dcc.Graph(figure=fig, config={"displayModeBar": False}),
            html.P(mae_str, style={"fontSize": "10px", "color": COLORS["muted"],
                                   "marginTop": "6px", "marginBottom": "0"}),
        ]))

    pred_section = html.Div(pred_cards)

    # Comparison bar chart (both models)
    metrics_section = html.Div()
    valid_results = {k: v for k, v in results.items() if "error" not in v}
    if len(valid_results) >= 2:
        comp_fig = metrics_bar_chart(valid_results)
        metrics_section = html.Div(style=S["card"], children=[
            dcc.Graph(figure=comp_fig, config={"displayModeBar": False}),
        ])

    status = f"✓ Loaded {len(df)} bars · Forecast {forecast_days}d · Model(s): {', '.join(results.keys())}"

    return price_fig, rsi_fig, header, pred_section, metrics_section, status, {}


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
