import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# ── Shared theme ──────────────────────────────────────────────────────────────
THEME = dict(
    bg="#0D1117",
    surface="#161B22",
    border="#30363D",
    text="#E6EDF3",
    muted="#8B949E",
    accent="#58A6FF",
    green="#3FB950",
    red="#F85149",
    amber="#D29922",
    purple="#BC8CFF",
    font="'IBM Plex Mono', monospace",
)

LAYOUT_BASE = dict(
    paper_bgcolor=THEME["bg"],
    plot_bgcolor=THEME["bg"],
    font=dict(family=THEME["font"], color=THEME["text"], size=11),
    margin=dict(l=50, r=20, t=40, b=40),
    legend=dict(
        bgcolor=THEME["surface"],
        bordercolor=THEME["border"],
        borderwidth=1,
        font=dict(size=10),
    ),
    xaxis=dict(
        gridcolor=THEME["border"],
        linecolor=THEME["border"],
        tickfont=dict(color=THEME["muted"]),
        rangeslider=dict(visible=False),
    ),
    yaxis=dict(
        gridcolor=THEME["border"],
        linecolor=THEME["border"],
        tickfont=dict(color=THEME["muted"]),
    ),
    hoverlabel=dict(
        bgcolor=THEME["surface"],
        bordercolor=THEME["border"],
        font=dict(family=THEME["font"], color=THEME["text"], size=11),
    ),
)


def candlestick_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """OHLC candlestick chart with volume bars and moving averages."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
            name="OHLC",
            increasing_line_color=THEME["green"],
            decreasing_line_color=THEME["red"],
            increasing_fillcolor=THEME["green"],
            decreasing_fillcolor=THEME["red"],
        ),
        row=1, col=1,
    )

    # Moving Averages
    for col, color, label in [
        ("SMA_20", THEME["accent"], "SMA 20"),
        ("SMA_50", THEME["amber"], "SMA 50"),
        ("EMA_20", THEME["purple"], "EMA 20"),
    ]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df[col], name=label,
                           line=dict(color=color, width=1.2), opacity=0.9),
                row=1, col=1,
            )

    # Bollinger Bands
    if "BB_Upper" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["BB_Upper"],
                name="BB Upper", line=dict(color=THEME["muted"], width=0.8, dash="dot"),
                showlegend=True,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["BB_Lower"],
                name="BB Lower", line=dict(color=THEME["muted"], width=0.8, dash="dot"),
                fill="tonexty", fillcolor="rgba(139,148,158,0.07)",
                showlegend=True,
            ),
            row=1, col=1,
        )

    # Volume bars
    colors = [THEME["green"] if c >= o else THEME["red"]
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume",
               marker_color=colors, opacity=0.6),
        row=2, col=1,
    )

    layout = {**LAYOUT_BASE}
    layout["title"] = dict(text=f"{ticker} — Price Chart", font=dict(size=13), x=0.01)
    layout["yaxis2"] = dict(
        gridcolor=THEME["border"], linecolor=THEME["border"],
        tickfont=dict(color=THEME["muted"]), title=dict(text="Volume", font=dict(size=10)),
    )
    layout["height"] = 520
    fig.update_layout(**layout)
    return fig


def prediction_chart(result: dict, ticker: str, model_name: str) -> go.Figure:
    """Actual vs predicted + future forecast."""
    fig = go.Figure()

    # Training actual
    fig.add_trace(go.Scatter(
        x=result["train_dates"], y=result["train_actual"],
        name="Train actual", line=dict(color=THEME["muted"], width=1),
    ))

    # Test actual
    fig.add_trace(go.Scatter(
        x=result["test_dates"], y=result["test_actual"],
        name="Test actual", line=dict(color=THEME["accent"], width=1.5),
    ))

    # Test predicted
    fig.add_trace(go.Scatter(
        x=result["test_dates"], y=result["test_pred"],
        name="Test predicted", line=dict(color=THEME["amber"], width=1.5, dash="dot"),
    ))

    # Future forecast
    fig.add_trace(go.Scatter(
        x=result["future_dates"], y=result["future_pred"],
        name="Forecast", line=dict(color=THEME["green"], width=2),
    ))

    # Confidence interval (Prophet only)
    if "future_lower" in result:
        fig.add_trace(go.Scatter(
            x=list(result["future_dates"]) + list(result["future_dates"])[::-1],
            y=list(result["future_upper"]) + list(result["future_lower"])[::-1],
            fill="toself",
            fillcolor="rgba(63,185,80,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% CI",
        ))

    # Vertical line at forecast start
    last_actual = result["test_dates"][-1]
    fig.add_vline(
        x=str(last_actual), line_width=1,
        line_dash="dash", line_color=THEME["muted"],
        annotation_text="Forecast →",
        annotation_font_color=THEME["muted"],
        annotation_font_size=10,
    )

    layout = {**LAYOUT_BASE}
    layout["title"] = dict(
        text=f"{ticker} — {model_name} Prediction", font=dict(size=13), x=0.01
    )
    layout["height"] = 420
    fig.update_layout(**layout)
    return fig


def rsi_chart(df: pd.DataFrame) -> go.Figure:
    """RSI oscillator chart."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"],
        name="RSI (14)",
        line=dict(color=THEME["purple"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(188,140,255,0.08)",
    ))

    # Overbought / oversold bands
    for level, color, label in [(70, THEME["red"], "Overbought"), (30, THEME["green"], "Oversold")]:
        fig.add_hline(y=level, line_width=1, line_dash="dot", line_color=color,
                      annotation_text=label, annotation_font_color=color,
                      annotation_font_size=9)

    layout = {**LAYOUT_BASE}
    layout["title"] = dict(text="RSI (14)", font=dict(size=12), x=0.01)
    layout["height"] = 200
    layout["yaxis"] = {**LAYOUT_BASE["yaxis"], "range": [0, 100]}
    fig.update_layout(**layout)
    return fig


def metrics_bar_chart(results: dict) -> go.Figure:
    """Side-by-side MAE / RMSE / MAPE for LSTM vs Prophet."""
    models = list(results.keys())
    metrics = ["mae", "rmse", "mape"]
    labels = ["MAE", "RMSE", "MAPE (%)"]
    colors = [THEME["accent"], THEME["amber"], THEME["purple"]]

    fig = go.Figure()
    x = np.arange(len(metrics))
    width = 0.3

    for i, (model, color) in enumerate(zip(models, [THEME["green"], THEME["amber"]])):
        values = [results[model].get(m, 0) for m in metrics]
        fig.add_trace(go.Bar(
            name=model,
            x=[f"{l}" for l in labels],
            y=[round(v, 4) for v in values],
            marker_color=color,
            opacity=0.85,
        ))

    layout = {**LAYOUT_BASE}
    layout["title"] = dict(text="Model Comparison — Error Metrics", font=dict(size=12), x=0.01)
    layout["barmode"] = "group"
    layout["height"] = 260
    fig.update_layout(**layout)
    return fig
