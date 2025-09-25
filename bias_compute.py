import json
from typing import Dict

import numpy as np
import pandas as pd
import toml

from common import ensure_dirs, zscore, safe_pct, regime_from_score, utc_now_iso

def compute_gold_bias(df: pd.DataFrame, cfg: Dict) -> Dict:
    lookback = cfg["zscore_lookback"]
    weights  = cfg["weights"]
    th       = cfg["regimes"]

    # Feature engineering (use *levels* for yields, *levels* for DXY/VIX; also include short-term momentum if desired)
    # Normalize each into z-scores with proper sign via weights when summing.

    zs = pd.DataFrame(index=df.index)
    zs["z_DXY"]     = zscore(df["DXY"], lookback)
    zs["z_REAL10Y"] = zscore(df["REAL10Y"], lookback)
    zs["z_UST2Y"]   = zscore(df["UST2Y"], lookback)
    zs["z_VIX"]     = zscore(df["VIX"], lookback)

    latest = zs.dropna().iloc[-1]  # require enough history

    # GoldBiasScore = sum( w_i * signed z_i )
    score = (
        weights["DXY"]     * latest["z_DXY"] +
        weights["REAL10Y"] * latest["z_REAL10Y"] +
        weights["UST2Y"]   * latest["z_UST2Y"] +
        weights["VIX"]     * latest["z_VIX"]
    )

    regime, intensity, risk = regime_from_score(float(score), th)

    payload = {
        "as_of_utc": utc_now_iso(),
        "features": {
            # raw latest levels
            "DXY": float(df["DXY"].iloc[-1]),
            "REAL10Y_pct": float(df["REAL10Y"].iloc[-1]),  # percent
            "UST2Y_pct": float(df["UST2Y"].iloc[-1]),
            "VIX": float(df["VIX"].iloc[-1]),
            # z-scores used
            "z": {k: float(latest[k]) for k in latest.index},
        },
        "weights": weights,
        "score": float(score),
        "regime": {
            "direction": regime,      # Bullish / Bearish / Neutral
            "intensity": intensity,   # Strong / Mild / Neutral
            "risk_factor": risk       # 1.0 / 0.7 / 0.5
        }
    }
    return payload

def main():
    ensure_dirs()
    cfg = toml.load("config.toml")
    feats_csv = cfg["output"]["csv_features"]
    out_json  = cfg["output"]["json_file"]

    df = pd.read_csv(feats_csv, parse_dates=["date"], index_col="date")
    # Sanity: enough history?
    if len(df) < cfg["min_history_days"]:
        raise RuntimeError(f"Not enough history ({len(df)}) to compute stable z-scores. Need at least {cfg['min_history_days']} rows.")

    payload = compute_gold_bias(df, cfg)

    # Save JSON for MT5
    from common import to_json_file
    to_json_file(payload, out_json)
    print(f"[OK] Wrote bias JSON -> {out_json}\n{json.dumps(payload, indent=2)[:600]}...")

if __name__ == "__main__":
    main()
