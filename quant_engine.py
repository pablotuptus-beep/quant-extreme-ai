
import requests
import numpy as np
import pandas as pd
from scipy.stats import genpareto

KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"

PAIR_MAP = {
    "BTCUSDT": "XBTUSD",
    "BTCUSD": "XBTUSD",
    "ETHUSDT": "ETHUSD",
    "ETHUSD": "ETHUSD",
    "SOLUSDT": "SOLUSD",
    "SOLUSD": "SOLUSD",
}

INTERVAL_MAP = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def fetch_klines(symbol="BTCUSDT", interval="1m", limit=720):
    symbol = symbol.upper()

    if symbol not in PAIR_MAP:
        raise ValueError(f"Unsupported trading pair: {symbol}")

    if interval not in INTERVAL_MAP:
        raise ValueError(f"Unsupported interval: {interval}")

    if not isinstance(limit, int) or limit < 2:
        raise ValueError("Limit must be an integer >= 2")

    response = requests.get(
        KRAKEN_OHLC_URL,
        params={
            "pair": PAIR_MAP[symbol],
            "interval": INTERVAL_MAP[interval],
        },
        timeout=20,
        headers={"User-Agent": "QuantExtremeAI/2.0"},
    )

    response.raise_for_status()
    payload = response.json()

    if payload.get("error"):
        raise ValueError(f"Kraken API error: {payload['error']}")

    result = payload.get("result", {})

    pair_key = next(
        (key for key in result if key != "last"),
        None,
    )

    if pair_key is None:
        raise ValueError("No market data returned by Kraken")

    columns = [
        "open_time", "open", "high", "low",
        "close", "vwap", "volume", "trades",
    ]

    df = pd.DataFrame(result[pair_key], columns=columns)

    if df.empty:
        raise ValueError("Empty market data")

    df["open_time"] = pd.to_datetime(
        pd.to_numeric(df["open_time"], errors="coerce"),
        unit="s",
        utc=True,
    )

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["open_time", "open", "high", "low", "close", "volume"]
    )

    df = df[
        ["open_time", "open", "high", "low", "close", "volume"]
    ]

    df = (
        df.sort_values("open_time")
        .drop_duplicates(subset=["open_time"])
        .tail(min(limit, 720))
        .reset_index(drop=True)
    )

    if len(df) < 60:
        raise ValueError("Insufficient valid market candles")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Invalid non-positive market prices")

    return df


def build_horizon_returns(candles, horizon_minutes=5):
    if horizon_minutes < 1:
        raise ValueError("Horizon must be at least 1 candle")

    close = pd.to_numeric(candles["close"], errors="coerce")

    returns = np.log(
        close / close.shift(horizon_minutes)
    )

    return (
        returns.replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


def _fit_one_tail(exceedances):
    values = np.asarray(exceedances, dtype=float)

    values = values[
        np.isfinite(values) & (values > 0)
    ]

    if len(values) < 30:
        return {
            "ok": False,
            "reason": "Fewer than 30 exceedances",
            "n": int(len(values)),
        }

    try:
        shape, _, scale = genpareto.fit(
            values,
            floc=0,
        )

        if (
            not np.isfinite(shape)
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Invalid GPD parameters")

        return {
            "ok": True,
            "shape_xi": float(shape),
            "scale_beta": float(scale),
            "n_exceedances": int(len(values)),
        }

    except Exception as error:
        return {
            "ok": False,
            "reason": str(error),
            "n": int(len(values)),
        }


def fit_evt_tails(returns, quantile=0.95):
    if not 0.90 <= quantile <= 0.99:
        raise ValueError("EVT quantile must be between 0.90 and 0.99")

    r = pd.Series(returns).replace(
        [np.inf, -np.inf], np.nan
    ).dropna().astype(float)

    if len(r) < 200:
        raise ValueError("Need at least 200 returns for EVT fitting")

    upper_threshold = float(r.quantile(quantile))

    losses = -r
    lower_threshold = float(losses.quantile(quantile))

    upper_exceedances = r[
        r > upper_threshold
    ] - upper_threshold

    lower_exceedances = losses[
        losses > lower_threshold
    ] - lower_threshold

    return {
        "sample_size": int(len(r)),
        "quantile": float(quantile),
        "upper_threshold": upper_threshold,
        "lower_loss_threshold": lower_threshold,
        "upper_gpd": _fit_one_tail(upper_exceedances),
        "lower_gpd": _fit_one_tail(lower_exceedances),
    }


def calculate_indicators(df):
    data = df.copy()

    required_columns = ["close", "high", "low"]

    for col in required_columns:
        if col not in data.columns:
            raise ValueError(f"Missing column: {col}")

        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    close = data["close"]
    high = data["high"]
    low = data["low"]

    if len(data) < 60:
        raise ValueError("At least 60 candles are required")

    if (close <= 0).any():
        raise ValueError("Invalid closing prices")

    # EMA
    data["ema_9"] = close.ewm(
        span=9, adjust=False
    ).mean()

    data["ema_21"] = close.ewm(
        span=21, adjust=False
    ).mean()

    data["ema_50"] = close.ewm(
        span=50, adjust=False
    ).mean()

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["rsi"] = 100 - (100 / (1 + rs))

    data.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi",
    ] = 100

    data.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "rsi",
    ] = 0

    data.loc[
        (avg_gain == 0) & (avg_loss == 0),
        "rsi",
    ] = 50

    # MACD
    ema12 = close.ewm(
        span=12, adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26, adjust=False
    ).mean()

    data["macd"] = ema12 - ema26

    data["macd_signal"] = data["macd"].ewm(
        span=9, adjust=False
    ).mean()

    # ATR
    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    data["atr"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    data["atr_pct"] = (
        data["atr"] / close * 100
    )

    return data


def generate_hybrid_signal(df, evt_model):
    data = calculate_indicators(df)

    if len(data) < 60:
        return {
            "signal": "WAIT",
            "reason": "Insufficient data",
        }

    last = data.iloc[-1]

    required = [
        "ema_9",
        "ema_21",
        "ema_50",
        "rsi",
        "macd",
        "macd_signal",
        "atr",
        "atr_pct",
    ]

    if last[required].isna().any():
        return {
            "signal": "WAIT",
            "reason": "Indicators not ready",
        }

    upper_ok = bool(
        evt_model.get("upper_gpd", {}).get("ok", False)
    )

    lower_ok = bool(
        evt_model.get("lower_gpd", {}).get("ok", False)
    )

    bullish = (
        last["ema_9"] > last["ema_21"] > last["ema_50"]
        and last["rsi"] > 50
        and last["macd"] > last["macd_signal"]
    )

    bearish = (
        last["ema_9"] < last["ema_21"] < last["ema_50"]
        and last["rsi"] < 50
        and last["macd"] < last["macd_signal"]
    )

    if not upper_ok or not lower_ok:
        signal = "WAIT"
        reason = "EVT model not reliable enough"

    elif bullish:
        signal = "LONG"
        reason = "Bullish technical alignment"

    elif bearish:
        signal = "WAIT"
        reason = "Bearish market – Spot entry disabled"

    else:
        signal = "WAIT"
        reason = "No clear market direction"

    return {
        "signal": signal,
        "reason": reason,
        "price": float(last["close"]),
        "rsi": float(last["rsi"]),
        "ema_9": float(last["ema_9"]),
        "ema_21": float(last["ema_21"]),
        "ema_50": float(last["ema_50"]),
        "macd": float(last["macd"]),
        "macd_signal": float(last["macd_signal"]),
        "atr": float(last["atr"]),
        "atr_pct": float(last["atr_pct"]),
        "evt_valid": bool(upper_ok and lower_ok),
    }
