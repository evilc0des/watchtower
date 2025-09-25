import os
import json
from datetime import datetime, timezone
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd

def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("out", exist_ok=True)

def utc_now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def last_n_years_start(n=5):
    return (datetime.utcnow() - relativedelta(years=n)).date()

def zscore(series: pd.Series, lookback: int) -> pd.Series:
    """Rolling z-score using mean/std over the past `lookback` points (exclusive of current)."""
    # shift to avoid look-ahead bias
    rolling_mean = series.shift(1).rolling(lookback, min_periods=max(60, lookback // 4)).mean()
    rolling_std  = series.shift(1).rolling(lookback, min_periods=max(60, lookback // 4)).std(ddof=0)
    z = (series - rolling_mean) / rolling_std
    return z.replace([np.inf, -np.inf], np.nan)

def safe_pct(series: pd.Series) -> pd.Series:
    return series.pct_change()

def to_json_file(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def clean_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill business days, drop entirely empty columns."""
    df = df.sort_index()
    # Reindex to business days to align disparate sources
    b = pd.date_range(df.index.min(), df.index.max(), freq="B")
    df = df.reindex(b)
    df = df.ffill()
    df = df.dropna(how="all", axis=1)
    return df

def regime_from_score(score: float, th):
    if score >= th["bullish_strong"]:
        return "Bullish", "Strong", 1.0
    if score >= th["bullish_mild"]:
        return "Bullish", "Mild", 0.7
    if score <= th["bearish_strong"]:
        return "Bearish", "Strong", 1.0
    if score <= th["bearish_mild"]:
        return "Bearish", "Mild", 0.7
    return "Neutral", "Neutral", 0.5
