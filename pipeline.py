"""
Data pipeline, database and self-correcting forecast.

Sources
  1. Yahoo Finance (yfinance)  - 15-min prices, daily prices, analyst ratings
  2. Finnhub company-news API  - headlines (falls back to Yahoo news if no key)
All data is stored in one SQLite database: data/market.db
"""
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------- settings ----------------
# read FINNHUB_API_KEY from a local .env file if it is not already set (keep .env out of GitHub)
ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(ENV_FILE):
    for line in open(ENV_FILE):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

DATA_DIR = os.getenv("DATA_DIR", "/data" if os.path.isdir("/data") else "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "market.db")
FINNHUB_KEY = os.getenv("FINNHUB_API_KEY", "")

# Watchlist grouped by GICS sector (3 peers per sector)
WATCHLIST = {
    "AAPL": "Information Technology", "MSFT": "Information Technology", "NVDA": "Information Technology",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "JNJ": "Health Care", "PFE": "Health Care", "UNH": "Health Care",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
}
TICKERS = list(WATCHLIST)
BENCHMARK = "SPY"          # market index used for beta
INTERVAL = "15m"           # one bar = 15 minutes
BAR = timedelta(minutes=15)
WINDOW = 26                # bars used to fit the model (26 x 15 min = 1 trading day)
BIAS_LAGS = 4              # recent errors used for error correction

analyzer = SentimentIntensityAnalyzer()


# ---------------- database ----------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (ticker, ts));
CREATE TABLE IF NOT EXISTS daily (
    ticker TEXT, date TEXT, close REAL, volume REAL,
    PRIMARY KEY (ticker, date));
CREATE TABLE IF NOT EXISTS news (
    ticker TEXT, ts TEXT, headline TEXT, source TEXT, url TEXT, api TEXT,
    score REAL, label TEXT,
    PRIMARY KEY (ticker, url));
CREATE TABLE IF NOT EXISTS info (
    ticker TEXT PRIMARY KEY, name TEXT, sector TEXT, rating TEXT,
    target_price REAL, n_analysts INTEGER, updated_at TEXT);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT, model TEXT, made_at TEXT, target_ts TEXT,
    raw REAL, bias REAL, predicted REAL, lower REAL, upper REAL,
    actual REAL, abs_error REAL, covered INTEGER, created_at TEXT,
    UNIQUE (ticker, model, made_at));
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def connect():
    return sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)


def init_db():
    con = connect()
    con.executescript(SCHEMA)
    con.commit()
    con.close()


def query(sql, params=()):
    con = connect()
    df = pd.read_sql_query(sql, con, params=params)
    con.close()
    return df


def execute_many(sql, rows):
    if not rows:
        return
    con = connect()
    con.executemany(sql, rows)
    con.commit()
    con.close()


def now_utc():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def fmt(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def set_meta(key, value):
    execute_many("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(key, str(value))])


def get_meta(key, default=""):
    df = query("SELECT value FROM meta WHERE key=?", (key,))
    return df.value.iloc[0] if len(df) else default


# ---------------- source 1: Yahoo Finance ----------------
def fetch_intraday(ticker):
    h = yf.Ticker(ticker).history(period="5d", interval=INTERVAL, auto_adjust=False)
    if h.empty:
        return 0
    h.index = h.index.tz_convert("UTC").tz_localize(None)
    h = h[h.index + BAR <= now_utc()]          # keep only finished bars
    rows = [(ticker, fmt(ts), r.Open, r.High, r.Low, r.Close, r.Volume) for ts, r in h.iterrows()]
    execute_many("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?)", rows)
    return len(rows)


def fetch_daily(ticker):
    h = yf.Ticker(ticker).history(period="1y", interval="1d", auto_adjust=True)
    if h.empty:
        return 0
    rows = [(ticker, ts.strftime("%Y-%m-%d"), r.Close, r.Volume) for ts, r in h.iterrows()]
    execute_many("INSERT OR REPLACE INTO daily VALUES (?,?,?,?)", rows)
    return len(rows)


def fetch_info(ticker):
    old = query("SELECT updated_at FROM info WHERE ticker=?", (ticker,))
    if len(old) and now_utc() - pd.Timestamp(old.updated_at.iloc[0]) < timedelta(hours=12):
        return
    try:
        i = yf.Ticker(ticker).info
    except Exception:
        i = {}
    row = (ticker, i.get("shortName", ticker), WATCHLIST.get(ticker, ""),
           (i.get("recommendationKey") or "n/a").replace("_", " "),
           i.get("targetMeanPrice"), i.get("numberOfAnalystOpinions"), fmt(now_utc()))
    execute_many("INSERT OR REPLACE INTO info VALUES (?,?,?,?,?,?,?)", [row])


# ---------------- source 2: news + sentiment ----------------
def label_sentiment(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def score_text(text):
    return analyzer.polarity_scores(text or "")["compound"]


def fetch_news_finnhub(ticker):
    today = now_utc().date()
    url = "https://finnhub.io/api/v1/company-news"
    params = {"symbol": ticker, "from": str(today - timedelta(days=7)), "to": str(today), "token": FINNHUB_KEY}
    items = requests.get(url, params=params, timeout=20).json()
    rows = []
    for n in items[:60]:
        ts = datetime.fromtimestamp(n["datetime"], timezone.utc).replace(tzinfo=None)
        s = score_text(n.get("headline", "") + ". " + (n.get("summary") or "")[:300])
        rows.append((ticker, fmt(ts), n.get("headline"), n.get("source"), n.get("url"), "Finnhub", s, label_sentiment(s)))
    return rows


def fetch_news_yahoo(ticker):
    rows = []
    for n in yf.Ticker(ticker).news or []:
        c = n.get("content", n)        # newer yfinance nests fields under "content"
        title = c.get("title", "")
        if "pubDate" in c:
            ts = pd.Timestamp(c["pubDate"]).tz_convert("UTC").tz_localize(None)
        else:
            ts = datetime.fromtimestamp(c.get("providerPublishTime", 0), timezone.utc).replace(tzinfo=None)
        prov = c.get("provider", {})
        source = prov.get("displayName") if isinstance(prov, dict) else c.get("publisher", "Yahoo")
        link = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or title
        s = score_text(title + ". " + (c.get("summary") or "")[:300])
        rows.append((ticker, fmt(ts), title, source, link, "Yahoo", s, label_sentiment(s)))
    return rows


def fetch_news(ticker):
    rows = []
    if FINNHUB_KEY:
        try:
            rows = fetch_news_finnhub(ticker)
        except Exception as e:
            print("Finnhub error", ticker, e)
    if not rows:
        rows = fetch_news_yahoo(ticker)
    execute_many("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?,?,?)", rows)
    return len(rows)


# ---------------- forecast with self-correction ----------------
def build_frame(ticker):
    """15-min closes + rolling 24h news sentiment for one ticker."""
    p = query("SELECT ts, close FROM prices WHERE ticker=? ORDER BY ts", (ticker,))
    p["ts"] = pd.to_datetime(p.ts)
    p["idx"] = np.arange(len(p), dtype=float)          # bar number = time trend
    n = query("SELECT ts, score FROM news WHERE ticker=? ORDER BY ts", (ticker,))
    if len(n) == 0 or len(p) == 0:
        p["sent"] = 0.0
        return p
    nt = pd.to_datetime(n.ts).values
    cs = np.concatenate([[0.0], np.cumsum(n.score.values)])
    bt = p.ts.values
    hi = np.searchsorted(nt, bt, side="right")
    lo = np.searchsorted(nt, bt - np.timedelta64(24, "h"), side="right")
    cnt = hi - lo
    p["sent"] = np.where(cnt > 0, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), 0.0)
    return p


def fit_ols(train):
    use_sent = train.sent.nunique() > 1          # drop sentiment if it is constant in the window
    cols = [np.ones(len(train)), train.idx] + ([train.sent] if use_sent else [])
    fit = sm.OLS(train.close.values, np.column_stack(cols)).fit()
    fit.use_sent = use_sent
    return fit


def forecast(fit, idx_next, sent):
    x = np.array([[1.0, idx_next, sent]]) if fit.use_sent else np.array([[1.0, idx_next]])
    f = fit.get_prediction(x).summary_frame(alpha=0.05)        # 95% prediction interval
    return f["mean"].iloc[0], f["obs_ci_lower"].iloc[0], f["obs_ci_upper"].iloc[0]


def predict_ticker(ticker):
    """
    Walk through every finished bar and forecast the NEXT bar's close with two models:
      static   - linear regression fitted once on the first WINDOW bars, never updated
      adaptive - refitted on the latest WINDOW bars every step, plus error correction
                 (adds the mean of its last BIAS_LAGS errors)
    Then fill in actual values for predictions whose next bar has arrived.
    """
    df = build_frame(ticker)
    if len(df) <= WINDOW:
        return 0
    pos = {fmt(t): i for i, t in enumerate(df.ts)}
    old = query("SELECT model, made_at, raw FROM predictions WHERE ticker=?", (ticker,))
    done = set(zip(old.model, old.made_at))
    raw_adaptive = {pos[m]: r for mo, m, r in zip(old.model, old.made_at, old.raw) if mo == "adaptive" and m in pos}

    static_fit = fit_ols(df.iloc[:WINDOW])
    created = fmt(now_utc())
    rows = []
    for i in range(WINDOW - 1, len(df)):
        made_at = fmt(df.ts.iloc[i])
        nxt = i + 1 < len(df)
        actual = df.close.iloc[i + 1] if nxt else None
        target = fmt(df.ts.iloc[i + 1]) if nxt else None
        for model in ["static", "adaptive"]:
            if (model, made_at) in done:
                continue
            if model == "static":
                fit, bias = static_fit, 0.0
            else:
                fit = fit_ols(df.iloc[i - WINDOW + 1: i + 1])
                errs = [df.close.iloc[j + 1] - raw_adaptive[j] for j in range(i - BIAS_LAGS, i) if j in raw_adaptive]
                bias = float(np.mean(errs)) if errs else 0.0
            raw, lo, hi = forecast(fit, df.idx.iloc[i] + 1, df.sent.iloc[i])
            if model == "adaptive":
                raw_adaptive[i] = raw
            pred, lo, hi = raw + bias, lo + bias, hi + bias
            err = abs(actual - pred) if nxt else None
            cov = int(lo <= actual <= hi) if nxt else None
            rows.append((ticker, model, made_at, target, raw, bias, pred, lo, hi, actual, err, cov, created))
    execute_many("""INSERT OR IGNORE INTO predictions
        (ticker, model, made_at, target_ts, raw, bias, predicted, lower, upper, actual, abs_error, covered, created_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)

    # score predictions that were waiting for their actual value
    pending = query("SELECT id, made_at, predicted, lower, upper FROM predictions "
                    "WHERE ticker=? AND actual IS NULL", (ticker,))
    upd = []
    for r in pending.itertuples():
        i = pos.get(r.made_at)
        if i is not None and i + 1 < len(df):
            a = df.close.iloc[i + 1]
            upd.append((a, fmt(df.ts.iloc[i + 1]), abs(a - r.predicted), int(r.lower <= a <= r.upper), r.id))
    execute_many("UPDATE predictions SET actual=?, target_ts=?, abs_error=?, covered=? WHERE id=?", upd)
    return len(rows)


# ---------------- one full refresh ----------------
def update_cycle():
    start = now_utc()
    for t in TICKERS + [BENCHMARK]:
        try:
            fetch_daily(t)
            if t != BENCHMARK:
                fetch_intraday(t)
                fetch_news(t)
                fetch_info(t)
                predict_ticker(t)
        except Exception as e:
            print("update error", t, e)
    set_meta("last_update", fmt(now_utc()))
    print(f"update done in {(now_utc() - start).seconds}s")


# ---------------- metrics for the dashboard ----------------
def screener():
    """One row per stock: momentum, risk, sentiment, analyst view, and a suggested action."""
    d = query("SELECT ticker, date, close, volume FROM daily ORDER BY date")
    if d.empty:
        return pd.DataFrame()
    close = d.pivot(index="date", columns="ticker", values="close")
    vol = d.pivot(index="date", columns="ticker", values="volume")
    rets = close.pct_change()
    news = query("SELECT ticker, ts, score FROM news")
    news = news[pd.to_datetime(news.ts) >= now_utc() - timedelta(days=3)]
    info = query("SELECT * FROM info").set_index("ticker")
    last = query("SELECT ticker, close FROM prices p WHERE ts=(SELECT MAX(ts) FROM prices WHERE ticker=p.ticker)")
    last = last.set_index("ticker").close

    out = []
    for t in TICKERS:
        if t not in close:
            continue
        c, r = close[t].dropna(), rets[t].dropna()
        both = rets[[t, BENCHMARK]].dropna().tail(60)
        beta = both[t].cov(both[BENCHMARK]) / both[BENCHMARK].var() if len(both) > 10 else np.nan
        price = last.get(t, c.iloc[-1])
        s = news[news.ticker == t].score
        sent = s.mean() if len(s) else 0.0
        tgt = info.target_price.get(t) if t in info.index else None
        out.append({
            "Ticker": t, "Sector": WATCHLIST[t], "Price": price,
            "1D %": (c.iloc[-1] / c.iloc[-2] - 1) * 100,
            "5D %": (c.iloc[-1] / c.iloc[-6] - 1) * 100,
            "1M %": (c.iloc[-1] / c.iloc[-22] - 1) * 100,
            "Volatility 20D %": r.tail(20).std() * np.sqrt(252) * 100,
            "Beta 60D": beta,
            "Volume vs 20D avg": vol[t].iloc[-1] / vol[t].tail(20).mean(),
            "Sentiment score": sent, "Sentiment": label_sentiment(sent), "News (3D)": len(s),
            "Analyst rating": info.rating.get(t, "n/a") if t in info.index else "n/a",
            "Target upside %": (tgt / price - 1) * 100 if tgt else np.nan,
        })
    df = pd.DataFrame(out)
    if df.empty:
        return df
    # compare each stock with its sector peers
    df["Momentum vs sector"] = df["5D %"] - df.groupby("Sector")["5D %"].transform("median")
    df["Risk vs sector"] = df["Volatility 20D %"] / df.groupby("Sector")["Volatility 20D %"].transform("median")
    df["Suggested action"] = df.apply(suggest, axis=1)
    return df


def suggest(r):
    mom, risk, sent = r["Momentum vs sector"], r["Risk vs sector"], r["Sentiment score"]
    if mom < 0 and sent <= -0.05:
        return "Weak: avoid / trim"
    if risk > 1.3 and sent < 0.05:
        return "High risk: watch, smaller size"
    if mom > 0 and sent >= 0.05 and risk <= 1.3:
        return "Favourable: risk justified"
    return "Mixed: hold & monitor"


if __name__ == "__main__":
    init_db()
    update_cycle()
    print(screener().round(2).to_string())
