import requests
import numpy as np
import pandas as pd
from scipy.stats import genpareto

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"


KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"


def fetch_klines(symbol="BTCUSDT", interval="1m", limit=720):
    pair_map = {
        "BTCUSDT": "XBTUSD",
        "BTCUSD": "XBTUSD"
    }

    interval_map = {
        "1m": 1,
        "5m": 5,
        "15m": 15,
        "30m": 30,
        "1h": 60,
        "4h": 240,
        "1d": 1440
    }

    if symbol not in pair_map:
        raise ValueError("Unsupported trading pair")

    if interval not in interval_map:
        raise ValueError("Unsupported interval")

    response = requests.get(
        KRAKEN_OHLC_URL,
        params={
            "pair": pair_map[symbol],
            "interval": interval_map[interval]
        },
        timeout=20
    )
    response.raise_for_status()

    payload = response.json()

    if payload.get("error"):
        raise ValueError(str(payload["error"]))

    result = payload["result"]
    pair_key = next(
        (key for key in result if key != "last"),
        None
    )

    if pair_key is None:
        raise ValueError("No market data returned")

    columns = [
        "open_time", "open", "high", "low",
        "close", "vwap", "volume", "trades"
    ]

    df = pd.DataFrame(result[pair_key], columns=columns)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df["open_time"] = pd.to_datetime(
        pd.to_numeric(df["open_time"]),
        unit="s",
        utc=True
    )

    return df[
        ["open_time", "open", "high", "low", "close", "volume"]
    ].tail(min(limit, 720)).reset_index(drop=True)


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
