# Stock Momentum & News Sentiment Dashboard

CPSC 4820 Data Visualization: Ritik, Manveen, Marco

**Live version:** https://huggingface.co/spaces/Aiperditosr/stock-momentum-dashboard

This guide shows how to run the dashboard on your own computer. It takes about 10 minutes.

---

## What you need

- **Python 3.11 or newer.** We tested on 3.12 and 3.14. Get it from https://www.python.org/downloads/. On Windows, tick **"Add python.exe to PATH"** during install.
- **An internet connection.** The app pulls live data from Yahoo Finance and Finnhub.
- **A free Finnhub API key.** Step 3 shows how to get one.

## Files

| File | What it does |
|---|---|
| `app.py` | The dashboard (Gradio): 4 tabs, plus a background updater that runs every 15 minutes |
| `pipeline.py` | Downloads the data, stores it in SQLite, scores sentiment, runs the forecasts |
| `requirements.txt` | The Python libraries to install |

---

## Step 1: Open a terminal in the project folder

- **Windows:** open the folder in File Explorer, click the address bar, type `cmd` and press Enter.
- **Mac:** right-click the folder and choose **New Terminal at Folder**.

Check your Python version:

```
python --version
```

On a Mac, use `python3` in place of `python` here and in every step below.

## Step 2: Install the libraries

Create a virtual environment, turn it on, then install:

**Windows**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Mac**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Once the environment is on, you'll see `(.venv)` at the start of the line. The install takes 2–3 minutes.

## Step 3: Get a free Finnhub API key

1. Go to https://finnhub.io/register and sign up with your email.
2. Log in and open the **Dashboard**.
3. Copy the **API key** shown at the top. It's a long string of letters and numbers.

The free plan is enough. We make about 12 calls every 15 minutes, well under the free limit of 60 per minute.

## Step 4: Save the key in a `.env` file

In the same terminal, run this, pasting your key after the `=`:

```
echo FINNHUB_API_KEY=your_key_here> .env
```

Leave no space before the `>`. This creates a file called `.env` in the project folder, which the app reads when it starts.

To make the file by hand instead, open Notepad and type one line: `FINNHUB_API_KEY=your_key_here`. Choose **Save as**, set **Save as type** to **All files**, and name it `.env`.

Keep this file private. Don't share it or upload it anywhere.

If you skip the key, the app still runs but takes its news from Yahoo Finance, so there are fewer headlines.

## Step 5: Run the app

```
python app.py
```

1. Wait until the terminal shows `Running on local URL: http://0.0.0.0:7860`.
2. Open **http://127.0.0.1:7860** in your browser.
3. Wait about 1 minute for the first data download. The terminal prints `update done in ...s` when it finishes, and the page updates by itself.

To stop the app, press `Ctrl + C` in the terminal.

## Step 6: Check it works

- **Top of the page:** the status line shows rows for prices, news and predictions.
- **Tab 1, Screener:** a scatter of 12 stocks and a table with a suggested action for each.
- **Tab 2, Stock detail:** the price line with the forecast band, and headlines with sentiment labels.
- **Tab 3, Prediction correction:** predicted vs actual charts and an error table for the static and adaptive models.

---

## Running it again later

You only need to install once. Next time, open a terminal in the folder and run:

**Windows**
```
.venv\Scripts\activate
python app.py
```

**Mac**
```
source .venv/bin/activate
python3 app.py
```

## Common problems

| Problem | Fix |
|---|---|
| `python` is not recognized | Reinstall Python and tick "Add python.exe to PATH", or try `py` instead of `python` |
| The page says "Loading data..." | Wait 1–2 minutes; the first download takes time |
| No new prices appear | US markets are open Monday to Friday, 9:30 am to 4:00 pm New York time. Outside those hours the app shows the last 5 trading days |
| Few or no headlines | Check `.env` is in the same folder as `app.py` and the key has no spaces around it |
| Port 7860 is already in use | Another copy of the app is running; close that terminal, or press `Ctrl + C` there |
| You want to start fresh | Stop the app and delete the `data` folder; the app rebuilds it on the next start |

## Where the data is stored

Everything is saved in `data/market.db`, a SQLite database created on first run. It has six tables: `prices`, `daily`, `info`, `news`, `predictions` and `meta`.

---

*Educational project, not investment advice. Data: Yahoo Finance (via yfinance) and the Finnhub company-news API. Sentiment: VADER.*
