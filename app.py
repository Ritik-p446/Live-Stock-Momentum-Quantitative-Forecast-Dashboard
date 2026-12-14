"""
Live Stock Momentum & News Sentiment Dashboard (Gradio)
Run:  python app.py
"""
import threading
import time
from datetime import timedelta

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import pipeline as pl

# Hugging Face ZeroGPU hardware requires at least one @spaces.GPU function to start.
# This app runs on CPU only, so this placeholder is never called. Skipped when running locally.
try:
    import spaces

    @spaces.GPU
    def zerogpu_placeholder():
        return "ok"
except ImportError:
    pass

REFRESH_SECONDS = 15 * 60     # pull new data every 15 minutes
UI_SECONDS = 60               # redraw the screen every minute

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERMILION, SKY, GREY, BLACK = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#8C8C8C", "#222222"
SENT_COLORS = {"Positive": BLUE, "Neutral": GREY, "Negative": VERMILION}
SECTORS = ["All"] + sorted(set(pl.WATCHLIST.values()))
DAYS = ["1", "3", "5", "All"]
DISCLAIMER = "*Educational tool, not investment advice. Data: Yahoo Finance (yfinance), Finnhub. Sentiment: VADER (Hutto & Gilbert, 2014).*"


# ---------------- background updater ----------------
def updater():
    while True:
        try:
            pl.update_cycle()
        except Exception as e:
            print("cycle failed", e)
        time.sleep(REFRESH_SECONDS)


def layout(fig, title, ytitle="", height=420):
    fig.update_layout(title=title, template="plotly_white", height=height, yaxis_title=ytitle,
                      font=dict(family="Arial", size=13), margin=dict(l=50, r=20, t=60, b=40),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    return fig


def empty_fig(msg="Loading data... first refresh takes about a minute."):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=15))
    fig.update_layout(template="plotly_white", height=300, xaxis_visible=False, yaxis_visible=False)
    return fig


def cutoff(days):
    return None if days == "All" else pl.now_utc() - timedelta(days=int(days))


def status_text():
    last = pl.get_meta("last_update", "not yet")
    n = pl.query("SELECT (SELECT COUNT(*) FROM prices) p, (SELECT COUNT(*) FROM news) n, "
                 "(SELECT COUNT(*) FROM predictions) f").iloc[0]
    return (f"**Last data refresh (UTC):** {last} · prices: {n.p:,} rows · news: {n.n:,} rows · "
            f"predictions: {n.f:,} rows · auto-refresh every 15 min")


# ---------------- tab 1: screener ----------------
def overview(sector):
    df = pl.screener()
    if df.empty:
        return pd.DataFrame(), empty_fig(), "Waiting for first data refresh...", status_text()
    if sector != "All":
        df = df[df.Sector == sector]

    fig = go.Figure()
    for lab, col in SENT_COLORS.items():
        d = df[df.Sentiment == lab]
        fig.add_trace(go.Scatter(
            x=d["Volatility 20D %"], y=d["5D %"], mode="markers+text", name=f"{lab} news",
            text=d.Ticker, textposition="top center", marker=dict(size=16, color=col, line=dict(width=1, color="white")),
            customdata=d[["Sector", "Suggested action"]],
            hovertemplate="%{text}<br>%{customdata[0]}<br>Volatility %{x:.1f}%<br>5D return %{y:.2f}%<br>%{customdata[1]}<extra></extra>"))
    fig.add_hline(y=0, line_dash="dot", line_color=GREY)
    fig.add_vline(x=df["Volatility 20D %"].median(), line_dash="dot", line_color=GREY,
                  annotation_text="median risk", annotation_position="top")
    layout(fig, "Risk vs momentum (top-left = strong momentum with lower risk)", "5-day return %")
    fig.update_layout(hovermode="closest", xaxis_title="20-day annualised volatility %")

    best = df[df["Suggested action"].str.startswith("Favourable")].Ticker.tolist()
    weak = df[df["Suggested action"].str.startswith(("Weak", "High"))].Ticker.tolist()
    summary = (f"### What this means\n"
               f"- **Momentum and news justify the risk:** {', '.join(best) or 'none right now'}\n"
               f"- **Risk not justified (watch / reduce):** {', '.join(weak) or 'none right now'}\n\n"
               "Rules: a stock is *Favourable* when its 5-day return beats the sector median, news is positive, and "
               "volatility is at most 1.3x the sector median. *High risk* = volatility above 1.3x peers without positive news. "
               "*Weak* = lagging peers with negative news.\n\n" + DISCLAIMER)
    table = df[["Ticker", "Sector", "Price", "1D %", "5D %", "Volatility 20D %", "Beta 60D", "Volume vs 20D avg",
                "Sentiment", "News (3D)", "Analyst rating", "Target upside %", "Suggested action"]].round(2)
    return table, fig, summary, status_text()


# ---------------- tab 2: stock detail ----------------
def stock_view(ticker, days, sent_filter):
    p = pl.query("SELECT ts, close, volume FROM prices WHERE ticker=? ORDER BY ts", (ticker,))
    if p.empty:
        return empty_fig(), "", pd.DataFrame()
    p["ts"] = pd.to_datetime(p.ts)
    f = pl.query("SELECT made_at, target_ts, predicted, lower, upper FROM predictions "
                 "WHERE ticker=? AND model='adaptive' ORDER BY made_at", (ticker,))
    f["made_at"] = pd.to_datetime(f.made_at)
    c = cutoff(days)
    if c is not None:
        p, f = p[p.ts >= c], f[f.made_at >= c]
    # draw each forecast at the time it is for (one bar after it was made)
    f["for_ts"] = pd.to_datetime(f.target_ts).fillna(f.made_at + pl.BAR)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.for_ts, y=f.upper, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f.for_ts, y=f.lower, fill="tonexty", fillcolor="rgba(86,180,233,0.25)",
                             line=dict(width=0), name="95% prediction band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=p.ts, y=p.close, name="Actual price", line=dict(color=BLACK, width=2)))
    fig.add_trace(go.Scatter(x=f.for_ts, y=f.predicted, name="Forecast (next 15 min)", line=dict(color=BLUE, dash="dot")))
    if len(f):
        nxt = f.iloc[-1]
        fig.add_trace(go.Scatter(x=[nxt.for_ts], y=[nxt.predicted], mode="markers", name="Latest forecast",
                                 marker=dict(color=ORANGE, size=12, symbol="diamond"),
                                 error_y=dict(type="data", symmetric=False, array=[nxt.upper - nxt.predicted],
                                              arrayminus=[nxt.predicted - nxt.lower], color=ORANGE)))
    layout(fig, f"{ticker} 15-minute price with live forecast", "Price (USD)")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    s = pl.screener()
    row = s[s.Ticker == ticker]
    md = ""
    if len(row):
        r = row.iloc[0]
        md = (f"### {ticker} · {r.Sector}\n"
              f"| Metric | Value | Meaning |\n|---|---|---|\n"
              f"| 5-day return | {r['5D %']:.2f}% ({r['Momentum vs sector']:+.2f} pts vs sector) | momentum |\n"
              f"| 20-day volatility | {r['Volatility 20D %']:.1f}% ({r['Risk vs sector']:.2f}x sector) | risk |\n"
              f"| Beta (60 days vs SPY) | {r['Beta 60D']:.2f} | >1 moves more than the market |\n"
              f"| Volume vs 20-day avg | {r['Volume vs 20D avg']:.2f}x | interest / conviction |\n"
              f"| News sentiment (3 days) | {r.Sentiment} ({r['Sentiment score']:+.2f}, {r['News (3D)']} articles) | tone of headlines |\n"
              f"| Analyst rating | {r['Analyst rating']} (target upside {r['Target upside %']:.1f}%) | street view |\n\n"
              f"**Suggested action: {r['Suggested action']}**")
        if len(f):
            nxt = f.iloc[-1]
            md += (f"\n\nNext 15-min forecast: **${nxt.predicted:.2f}** "
                   f"(95% band ${nxt.lower:.2f} to ${nxt.upper:.2f}).")

    n = pl.query("SELECT ts AS 'Time (UTC)', label AS Sentiment, ROUND(score,2) AS Score, headline AS Headline, "
                 "source AS Source, api AS API FROM news WHERE ticker=? ORDER BY ts DESC LIMIT 100", (ticker,))
    if sent_filter != "All":
        n = n[n.Sentiment == sent_filter]
    return fig, md, n


# ---------------- tab 3: prediction correction ----------------
def correction_view(ticker, days):
    sql = "SELECT ticker, model, made_at, target_ts, predicted, lower, upper, actual, abs_error, covered, bias FROM predictions WHERE actual IS NOT NULL"
    f = pl.query(sql + ("" if ticker == "All" else " AND ticker=?"), () if ticker == "All" else (ticker,))
    if f.empty:
        return empty_fig("No scored predictions yet."), empty_fig(""), "", pd.DataFrame()
    f["made_at"] = pd.to_datetime(f.made_at)
    f["target_ts"] = pd.to_datetime(f.target_ts)
    c = cutoff(days)
    if c is not None:
        f = f[f.made_at >= c]
    f["pct_error"] = f.abs_error / f.actual * 100

    # chart 1: predicted vs actual (single stock) or error over time (all stocks)
    fig1 = go.Figure()
    if ticker != "All":
        a = f[f.model == "adaptive"].sort_values("target_ts")
        s = f[f.model == "static"].sort_values("target_ts")
        fig1.add_trace(go.Scatter(x=a.target_ts, y=a.upper, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig1.add_trace(go.Scatter(x=a.target_ts, y=a.lower, fill="tonexty", fillcolor="rgba(86,180,233,0.25)",
                                  line=dict(width=0), name="Adaptive 95% band", hoverinfo="skip"))
        fig1.add_trace(go.Scatter(x=a.target_ts, y=a.actual, name="Actual", line=dict(color=BLACK, width=2)))
        fig1.add_trace(go.Scatter(x=a.target_ts, y=a.predicted, name="Adaptive (self-correcting)", line=dict(color=BLUE)))
        fig1.add_trace(go.Scatter(x=s.target_ts, y=s.predicted, name="Static (never updated)", line=dict(color=ORANGE, dash="dash")))
        layout(fig1, f"{ticker}: predicted vs actual price", "Price (USD)")
    else:
        g = f.groupby(["model", f.target_ts.dt.floor("D")]).pct_error.mean().reset_index()
        for m, col in [("static", ORANGE), ("adaptive", BLUE)]:
            d = g[g.model == m]
            fig1.add_trace(go.Bar(x=d.target_ts, y=d.pct_error, name=m.capitalize(), marker_color=col))
        layout(fig1, "Average daily % error, all stocks", "Mean absolute % error")
    fig1.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    # chart 2: rolling error (falls as the adaptive model corrects itself)
    fig2 = go.Figure()
    for m, col, dash in [("static", ORANGE, "dash"), ("adaptive", BLUE, "solid")]:
        d = f[f.model == m].sort_values("target_ts")
        d = d.groupby("target_ts").pct_error.mean()           # average across stocks if "All"
        fig2.add_trace(go.Scatter(x=d.index, y=d.rolling(pl.WINDOW, min_periods=3).mean(),
                                  name=f"{m.capitalize()} rolling error", line=dict(color=col, dash=dash, width=2.5)))
    layout(fig2, "Rolling mean absolute % error (last 26 bars ≈ 1 trading day)", "MAPE %", height=360)
    fig2.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    # summary numbers
    st = f.groupby("model").agg(MAPE=("pct_error", "mean"), MAE=("abs_error", "mean"),
                                coverage=("covered", "mean"), n=("pct_error", "size"))
    a_ = f[f.model == "adaptive"].sort_values("made_at")
    half = len(a_) // 2
    first, second = a_.pct_error.iloc[:half].mean(), a_.pct_error.iloc[half:].mean()
    md = "### How the forecast corrects itself\n"
    if {"static", "adaptive"} <= set(st.index):
        imp = (1 - st.MAPE["adaptive"] / st.MAPE["static"]) * 100
        md += (f"| Model | Mean abs % error | Mean abs error ($) | Actual inside 95% band | Scored forecasts |\n|---|---|---|---|---|\n"
               f"| Static (fit once) | {st.MAPE['static']:.3f}% | {st.MAE['static']:.3f} | {st.coverage['static']*100:.0f}% | {st.n['static']} |\n"
               f"| Adaptive (refit + error correction) | {st.MAPE['adaptive']:.3f}% | {st.MAE['adaptive']:.3f} | {st.coverage['adaptive']*100:.0f}% | {st.n['adaptive']} |\n\n"
               f"**The adaptive model's error is {imp:.0f}% lower than the static model's.** ")
    if half > 5:
        md += f"Adaptive error in the first half of this period: {first:.3f}%, second half: {second:.3f}%."
    md += ("\n\n**Method.** Every 15 minutes each model forecasts the next 15-minute close with a linear regression "
           "(price ~ time trend + 24-hour news sentiment) and a 95% prediction interval. "
           "The *static* model was fitted once on the first trading day and never changes, so its trend drifts away from the market. "
           "The *adaptive* model refits on the latest 26 bars every step and adds the average of its last 4 errors "
           "(error correction), so each new actual value pulls the next forecast back on track. "
           "When the next bar arrives, the actual value is stored next to the forecast and the error is recorded.")
    tbl = f[f.model == "adaptive"].sort_values("made_at", ascending=False).head(50)
    tbl = tbl[["ticker", "made_at", "target_ts", "predicted", "lower", "upper", "actual", "abs_error", "bias", "covered"]].round(3)
    return fig1, fig2, md, tbl


# ---------------- tab 4: about ----------------
ABOUT = f"""
## Who this is for
**Portfolio managers and junior analysts** screening stocks for short-term trades.
The decision: *does a stock's current momentum and news sentiment justify its short-term volatility risk compared with sector peers?*
Possible actions: enter / add, hold & monitor, watch with smaller size, avoid / trim.

## Data sources (all stored in one SQLite database)
| Source | What | Table |
|---|---|---|
| Yahoo Finance via `yfinance` | 15-min prices, 1-year daily prices, analyst ratings, SPY benchmark | `prices`, `daily`, `info` |
| Finnhub company-news API (fallback: Yahoo news) | Headlines from the last 7 days | `news` |
| VADER sentiment model | Positive / Neutral / Negative label per headline | `news.score`, `news.label` |
| Forecast engine | Every forecast with its 95% band and the actual value once known | `predictions` |

Watchlist ({len(pl.TICKERS)} stocks, 4 GICS sectors): {", ".join(f"{t} ({s})" for t, s in pl.WATCHLIST.items())}.

## Metrics
- **Returns:** 1-day, 5-day, 1-month price change. **Momentum vs sector:** 5-day return minus the sector median.
- **Volatility:** standard deviation of daily returns over 20 days, annualised (x √252).
- **Beta:** covariance with SPY ÷ SPY variance, 60 trading days.
- **Sentiment:** mean VADER compound score of headlines in the last 3 days (≥0.05 Positive, ≤−0.05 Negative).

## Design choices
Okabe-Ito colour-blind-safe palette (blue = positive, vermilion = negative, grey = neutral; no red/green pairs).
Related controls and charts are grouped together (Gestalt proximity), every chart has a plain-language explanation,
axes are labelled with units, and uncertainty is always shown as a 95% band.

## References
- Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*.
- Okabe, M., & Ito, K. (2008). Color Universal Design. https://jfly.uni-koeln.de/color/
- Yahoo Finance via yfinance: https://github.com/ranaroussi/yfinance · Finnhub API: https://finnhub.io/docs/api

{DISCLAIMER}
"""


# ---------------- layout ----------------
with gr.Blocks(title="Stock Momentum & Sentiment Dashboard", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Live Stock Momentum & News Sentiment Dashboard\n"
                "Does a stock's momentum and news sentiment justify its short-term risk compared with sector peers?")
    status = gr.Markdown()

    with gr.Tab("1. Screener"):
        sector = gr.Dropdown(SECTORS, value="All", label="GICS sector")
        with gr.Row():
            scatter = gr.Plot(scale=3)
            summary = gr.Markdown()
        table = gr.Dataframe(label="Sector screener", wrap=True)

    with gr.Tab("2. Stock detail"):
        with gr.Row():
            ticker = gr.Dropdown(pl.TICKERS, value=pl.TICKERS[0], label="Stock")
            days = gr.Radio(DAYS, value="3", label="Days shown")
            sent_filter = gr.Dropdown(["All", "Positive", "Neutral", "Negative"], value="All", label="News sentiment filter")
        price_plot = gr.Plot()
        metrics = gr.Markdown()
        news_table = gr.Dataframe(label="Latest headlines with sentiment", wrap=True)

    with gr.Tab("3. Prediction correction"):
        with gr.Row():
            c_ticker = gr.Dropdown(["All"] + pl.TICKERS, value=pl.TICKERS[0], label="Stock")
            c_days = gr.Radio(DAYS, value="All", label="Days shown")
        pv_plot = gr.Plot()
        err_plot = gr.Plot()
        c_md = gr.Markdown()
        c_table = gr.Dataframe(label="Latest adaptive forecasts vs actual values")

    with gr.Tab("4. About & data"):
        gr.Markdown(ABOUT)

    # events: controls
    sector.change(overview, sector, [table, scatter, summary, status])
    for comp in [ticker, days, sent_filter]:
        comp.change(stock_view, [ticker, days, sent_filter], [price_plot, metrics, news_table])
    for comp in [c_ticker, c_days]:
        comp.change(correction_view, [c_ticker, c_days], [pv_plot, err_plot, c_md, c_table])

    # events: first load + auto refresh
    demo.load(overview, sector, [table, scatter, summary, status])
    demo.load(stock_view, [ticker, days, sent_filter], [price_plot, metrics, news_table])
    demo.load(correction_view, [c_ticker, c_days], [pv_plot, err_plot, c_md, c_table])
    timer = gr.Timer(UI_SECONDS)
    timer.tick(overview, sector, [table, scatter, summary, status])
    timer.tick(stock_view, [ticker, days, sent_filter], [price_plot, metrics, news_table])
    timer.tick(correction_view, [c_ticker, c_days], [pv_plot, err_plot, c_md, c_table])


if __name__ == "__main__":
    pl.init_db()
    threading.Thread(target=updater, daemon=True).start()
    demo.launch(server_name="0.0.0.0")
