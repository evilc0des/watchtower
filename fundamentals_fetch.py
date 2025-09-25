import os
from datetime import datetime
from typing import Optional

import pandas as pd
import requests
import yfinance as yf
import toml

from common import ensure_dirs, last_n_years_start, clean_daily

FRED_API = "https://api.stlouisfed.org/fred/series/observations"

def fetch_fred_series(series_id: str, api_key: Optional[str], start_date: str) -> pd.Series:
    if not api_key:
        raise RuntimeError("FRED API key not set; set FRED_API_KEY env var to use FRED endpoints.")
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start_date,
    }
    r = requests.get(FRED_API, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()["observations"]
    s = pd.Series(
        {pd.to_datetime(x["date"]).date(): (None if x["value"] in ("", ".") else float(x["value"])) for x in data},
        name=series_id,
    )
    s = s.sort_index()
    s.index = pd.to_datetime(s.index)
    return s

def fetch_yahoo_close(ticker: str, start: str) -> pd.Series:
    df = yf.download(ticker, start=start, progress=False, auto_adjust=False, interval="1d")
    if df.empty:
        raise RuntimeError(f"Yahoo returned empty for {ticker}")
    s = df["Adj Close"].rename(ticker)
    s.index = pd.to_datetime(s.index)
    return s

def main():
    ensure_dirs()
    cfg = toml.load("config.toml")
    start = str(last_n_years_start(8))  # 8 years of history

    fred_key = os.environ.get("FRED_API_KEY")
    out_csv = cfg["output"]["csv_features"]

    # --- Build DataFrame ---
    cols = {}

    # DXY via Yahoo
    try:
        cols["DXY"] = fetch_yahoo_close(cfg["sources"]["yahoo_DXY"], start)
    except Exception as e:
        # Optional: fallback to broad USD index from FRED (DTWEXBGS) if you prefer that proxy.
        # For now, surface the error clearly.
        raise RuntimeError("Failed to fetch DXY from Yahoo. Consider switching to DTWEXBGS from FRED.") from e

    # VIX: prefer FRED VIXCLS; fallback to Yahoo ^VIX
    try:
        vix = fetch_fred_series(cfg["sources"]["fred_VIX"], fred_key, start)
        cols["VIX"] = vix
    except Exception:
        cols["VIX"] = fetch_yahoo_close(cfg["sources"]["yahoo_VIX"], start)

    # Real 10Y (TIPS) and 2Y UST from FRED
    try:
        cols["REAL10Y"] = fetch_fred_series(cfg["sources"]["fred_REAL10Y"], fred_key, start)  # percent levels
        cols["UST2Y"]   = fetch_fred_series(cfg["sources"]["fred_UST2Y"],   fred_key, start)  # percent levels
    except Exception as e:
        raise RuntimeError("Failed to fetch yields from FRED. Set FRED_API_KEY and check connectivity.") from e

    df = pd.concat(cols.values(), axis=1)
    df.columns = list(cols.keys())
    df = clean_daily(df)

    # Save raw/clean features
    df.to_csv(out_csv, index_label="date")
    print(f"[OK] Saved daily features -> {out_csv} | rows={len(df)} cols={len(df.columns)}")

if __name__ == "__main__":
    main()
