import requests
import numpy as np
import pandas as pd
from scipy.stats import genpareto

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"

def fetch_klines(symbol="BTCUSDT", interval="1m", limit=1000):
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    response = requests.get(BINANCE_KLINES_URL, params=params, timeout=15)
    response.raise_for_status()
    rows = response.json()
    if not rows:
        raise ValueError("Exchange returned no candles")
    columns = ["open_time","open","high","low","close","volume","close_time",
               "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
    df = pd.DataFrame(rows, columns=columns)
    for col in ["open","high","low","close","volume"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df[["open_time","open","high","low","close","volume"]]

def build_horizon_returns(candles, horizon_minutes=5):
    close = candles["close"].astype(float)
    r = np.log(close / close.shift(horizon_minutes)).dropna()
    return r.replace([np.inf, -np.inf], np.nan).dropna()

def _fit_one_tail(exceedances):
    x = np.asarray(exceedances, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 30:
        return {"ok": False, "reason": "Fewer than 30 exceedances", "n": int(len(x))}
    shape, _, scale = genpareto.fit(x, floc=0)
    if not np.isfinite(shape) or not np.isfinite(scale) or scale <= 0:
        return {"ok": False, "reason": "Unstable fit", "n": int(len(x))}
    return {"ok": True, "shape_xi": float(shape), "scale_beta": float(scale),
            "n_exceedances": int(len(x))}

def fit_evt_tails(returns, quantile=0.95):
    r = pd.Series(returns).dropna().astype(float)
    if len(r) < 200:
        raise ValueError("Need at least 200 returns for EVT fitting")
    upper_u = float(r.quantile(quantile))
    losses = -r
    lower_u = float(losses.quantile(quantile))
    upper_exc = r[r > upper_u] - upper_u
    lower_exc = losses[losses > lower_u] - lower_u
    return {
        "sample_size": int(len(r)),
        "upper_threshold": upper_u,
        "lower_loss_threshold": lower_u,
        "upper_gpd": _fit_one_tail(upper_exc),
        "lower_gpd": _fit_one_tail(lower_exc),
    }
