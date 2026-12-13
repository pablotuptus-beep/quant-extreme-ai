
import json
import os
import tempfile
from datetime import datetime, timezone

import pandas as pd
import requests

from quant_engine import (
    fetch_klines,
    build_horizon_returns,
    fit_evt_tails,
    generate_hybrid_signal,
    calculate_indicators,
)


# ==========================================
# CONFIGURATION
# ==========================================

STATE_FILE = "paper_state.json"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

INTERVAL = "1m"
CANDLE_LIMIT = 720
HORIZON = 5
EVT_QUANTILE = 0.95

INITIAL_CASH = 500.0
RISK_PERCENT = 1.0

STOP_ATR_MULTIPLIER = 1.0
TARGET_R_MULTIPLIER = 2.0

MAX_POSITIONS = 3
FEE_RATE = 0.001

KRAKEN_TICKER_URL = "https://api.kraken.com/0/public/Ticker"


# ==========================================
# TIME AND FX
# ==========================================

def now_utc():
    return datetime.now(timezone.utc).isoformat()


def fetch_usd_to_eur():
    response = requests.get(
        KRAKEN_TICKER_URL,
        params={"pair": "EURUSD"},
        timeout=20,
        headers={"User-Agent": "QuantExtremeAI/4.0"},
    )

    response.raise_for_status()

    payload = response.json()

    if payload.get("error"):
        raise ValueError(f"FX API error: {payload['error']}")

    result = payload.get("result", {})

    ticker = next(iter(result.values()), None)

    if not ticker:
        raise ValueError("Missing EURUSD ticker")

    eurusd = float(ticker["c"][0])

    if eurusd <= 0:
        raise ValueError("Invalid EURUSD price")

    # EURUSD = USD za 1 EUR.
    return 1.0 / eurusd


# ==========================================
# PORTFOLIO STATE
# ==========================================

def default_state():
    return {
        "version": 4,
        "accounting_currency": "EUR",
        "initial_cash": INITIAL_CASH,
        "cash": INITIAL_CASH,
        "realized_pnl": 0.0,
        "positions": {},
        "history": [],
        "last_processed": {},
        "last_prices": {},
        "last_fx": None,
        "created_at": now_utc(),
        "updated_at": now_utc(),
    }


def load_state():
    if not os.path.exists(STATE_FILE):
        return default_state()

    with open(STATE_FILE, "r", encoding="utf-8") as file:
        state = json.load(file)

    required = [
        "cash",
        "positions",
        "history",
        "last_processed",
        "realized_pnl",
    ]

    for key in required:
        if key not in state:
            raise ValueError(f"Missing state field: {key}")

    if not isinstance(state["positions"], dict):
        raise ValueError("Invalid positions")

    if not isinstance(state["history"], list):
        raise ValueError("Invalid history")

    # Nie mieszamy starej księgowości USD
    # z nową księgowością EUR.
    if state.get("version", 0) < 4 and state["positions"]:
        raise ValueError(
            "Legacy positions detected. "
            "Close or manually reconcile old positions "
            "before upgrading accounting."
        )

    state.setdefault("initial_cash", INITIAL_CASH)
    state.setdefault("last_prices", {})
    state.setdefault("last_fx", None)
    state.setdefault("created_at", now_utc())
    state.setdefault("updated_at", now_utc())

    state["version"] = 4
    state["accounting_currency"] = "EUR"

    return state


def save_state(state):
    state["updated_at"] = now_utc()

    directory = os.path.dirname(
        os.path.abspath(STATE_FILE)
    )

    fd, temp_path = tempfile.mkstemp(
        prefix="paper_state_",
        suffix=".tmp",
        dir=directory,
    )

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                state,
                file,
                indent=2,
                ensure_ascii=False,
            )

        os.replace(temp_path, STATE_FILE)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ==========================================
# PORTFOLIO VALUATION
# ==========================================

def portfolio_value(state, prices=None, fx=None):
    prices = prices or {}
    fx = fx or state.get("last_fx")

    if fx is None or fx <= 0:
        raise ValueError("Missing valid USD/EUR rate")

    equity = float(state["cash"])

    for symbol, position in state["positions"].items():
        mark_price = prices.get(
            symbol,
            state["last_prices"].get(
                symbol,
                position["entry"],
            ),
        )

        equity += (
            position["quantity"]
            * mark_price
            * fx
        )

    return equity


# ==========================================
# MARKET ANALYSIS
# ==========================================

def analyze_symbol(symbol):
    df = fetch_klines(
        symbol,
        interval=INTERVAL,
        limit=CANDLE_LIMIT,
    )

    if df is None or len(df) < 250:
        raise ValueError(
            f"{symbol}: insufficient market data"
        )

    # Exclude potentially open candle.
    closed = (
        df.iloc[:-1]
        .copy()
        .reset_index(drop=True)
    )

    if len(closed) < 250:
        raise ValueError(
            f"{symbol}: insufficient closed candles"
        )

    returns = build_horizon_returns(
        closed,
        horizon_minutes=HORIZON,
    )

    evt_model = fit_evt_tails(
        returns,
        quantile=EVT_QUANTILE,
    )

    signal = generate_hybrid_signal(
        closed,
        evt_model,
    )

    indicators = calculate_indicators(closed)

    closed["atr"] = indicators["atr"]

    last = closed.iloc[-1]

    return {
        "df": closed,
        "signal": signal.get("signal", "WAIT"),
        "reason": signal.get("reason", ""),
        "price": float(last["close"]),
        "atr": float(last["atr"]),
        "rsi": float(signal.get("rsi", 0.0)),
        "evt_valid": bool(
            signal.get("evt_valid", False)
        ),
    }


# ==========================================
# CLOSE POSITION
# ==========================================

def close_position(
    state,
    symbol,
    position,
    exit_price,
    reason,
    fx,
):
    entry = float(position["entry"])
    quantity = float(position["quantity"])

    entry_fee = float(position["entry_fee"])

    gross_pnl = (
        (exit_price - entry)
        * quantity
        * fx
    )

    exit_fee = (
        exit_price
        * quantity
        * fx
        * FEE_RATE
    )

    net_pnl = (
        gross_pnl
        - entry_fee
        - exit_fee
    )

    proceeds = (
        exit_price
        * quantity
        * fx
        - exit_fee
    )

    state["cash"] += proceeds
    state["realized_pnl"] += net_pnl

    state["history"].append({
        "symbol": symbol,
        "direction": "LONG",
        "entry_time": position["entry_time"],
        "exit_time": now_utc(),
        "entry_usd": round(entry, 8),
        "exit_usd": round(exit_price, 8),
        "quantity": round(quantity, 10),
        "gross_pnl_eur": round(gross_pnl, 4),
        "pnl_eur": round(net_pnl, 4),
        "reason": reason,
        "fees_eur": round(
            entry_fee + exit_fee,
            4,
        ),
        "fx_usd_to_eur": fx,
    })

    del state["positions"][symbol]

    print(
        f"CLOSE {symbol}: {reason} | "
        f"net PnL={net_pnl:.4f} EUR"
    )


# ==========================================
# STOP LOSS / TAKE PROFIT
# ==========================================

def check_position_candle(
    state,
    symbol,
    position,
    candle,
    fx,
):
    low = float(candle["low"])
    high = float(candle["high"])
    open_price = float(candle["open"])

    hit_sl = low <= position["stop"]
    hit_tp = high >= position["target"]

    # Conservative assumption:
    # if both levels are hit, SL first.
    if hit_sl:
        exit_price = position["stop"]

        if open_price < position["stop"]:
            exit_price = open_price

        close_position(
            state,
            symbol,
            position,
            exit_price,
            "STOP LOSS",
            fx,
        )

        return True

    if hit_tp:
        exit_price = position["target"]

        if open_price > position["target"]:
            exit_price = open_price

        close_position(
            state,
            symbol,
            position,
            exit_price,
            "TAKE PROFIT",
            fx,
        )

        return True

    return False


# ==========================================
# OPEN POSITION
# ==========================================

def open_position(
    state,
    symbol,
    price,
    atr,
    candle_time,
    fx,
):
    if not all(
        pd.notna(value) and value > 0
        for value in [price, atr, fx]
    ):
        return False

    if len(state["positions"]) >= MAX_POSITIONS:
        print(f"{symbol}: maximum positions reached")
        return False

    if symbol in state["positions"]:
        return False

    state["last_prices"][symbol] = float(price)

    equity = portfolio_value(
        state,
        fx=fx,
    )

    risk_budget = (
        equity * RISK_PERCENT / 100.0
    )

    stop_distance = max(
        atr * STOP_ATR_MULTIPLIER,
        price * 0.001,
    )

    stop = price - stop_distance

    target = (
        price
        + stop_distance * TARGET_R_MULTIPLIER
    )

    if stop <= 0:
        return False

    # Convert price risk and fees into EUR.
    risk_per_unit = (
        stop_distance * fx
        + price * fx * FEE_RATE
        + stop * fx * FEE_RATE
    )

    if risk_per_unit <= 0:
        return False

    quantity_by_risk = (
        risk_budget / risk_per_unit
    )

    quantity_by_cash = (
        state["cash"]
        / (price * fx * (1 + FEE_RATE))
    )

    quantity = min(
        quantity_by_risk,
        quantity_by_cash,
    )

    if quantity <= 0:
        return False

    notional_eur = quantity * price * fx

    entry_fee = notional_eur * FEE_RATE

    total_cost = notional_eur + entry_fee

    if total_cost > state["cash"]:
        return False

    state["cash"] -= total_cost

    state["positions"][symbol] = {
        "direction": "LONG",
        "entry": float(price),
        "quantity": float(quantity),
        "notional_eur": float(notional_eur),
        "entry_fee": float(entry_fee),
        "stop": float(stop),
        "target": float(target),
        "entry_time": candle_time,
    }

    print(
        f"OPEN {symbol} | "
        f"entry={price:.8f} USD | "
        f"SL={stop:.8f} | "
        f"TP={target:.8f} | "
        f"quantity={quantity:.8f} | "
        f"risk={risk_budget:.2f} EUR"
    )

    return True


# ==========================================
# PROCESS MARKET
# ==========================================

def process_symbol(state, symbol, fx):
    market = analyze_symbol(symbol)

    market_df = market["df"]

    state["last_prices"][symbol] = market["price"]

    last_processed = state["last_processed"].get(
        symbol
    )

    if last_processed:
        last_time = pd.Timestamp(last_processed)

        if last_time.tzinfo is None:
            last_time = last_time.tz_localize("UTC")
        else:
            last_time = last_time.tz_convert("UTC")

        new_candles = market_df[
            pd.to_datetime(
                market_df["open_time"],
                utc=True,
            ) > last_time
        ].copy()

    else:
        new_candles = market_df.copy()

    if new_candles.empty:
        print(f"{symbol}: no new candles")
        return market["price"]

    print(
        f"{symbol}: {market['signal']} | "
        f"price={market['price']:.8f} USD | "
        f"RSI={market['rsi']:.2f} | "
        f"EVT={market['evt_valid']} | "
        f"reason={market['reason']}"
    )

    had_position = symbol in state["positions"]

    closed_this_cycle = False

    if had_position:
        position = state["positions"][symbol]

        entry_time = pd.Timestamp(
            position["entry_time"]
        )

        if entry_time.tzinfo is None:
            entry_time = entry_time.tz_localize("UTC")
        else:
            entry_time = entry_time.tz_convert("UTC")

        for _, candle in new_candles.iterrows():
            candle_time = pd.Timestamp(
                candle["open_time"]
            )

            if candle_time <= entry_time:
                continue

            was_closed = check_position_candle(
                state,
                symbol,
                position,
                candle,
                fx,
            )

            if was_closed:
                closed_this_cycle = True
                break

    # Never reopen immediately after an exit.
    if (
        not had_position
        and symbol not in state["positions"]
        and market["signal"] == "LONG"
    ):
        latest_time = pd.Timestamp(
            market_df.iloc[-1]["open_time"]
        ).isoformat()

        open_position(
            state,
            symbol,
            market["price"],
            market["atr"],
            latest_time,
            fx,
        )

    elif closed_this_cycle:
        print(
            f"{symbol}: position closed; "
            "new entry deferred to next cycle"
        )

    latest_time = pd.Timestamp(
        market_df.iloc[-1]["open_time"]
    ).isoformat()

    state["last_processed"][symbol] = latest_time

    return market["price"]


# ==========================================
# MAIN ENGINE
# ==========================================

def run():
    print("=" * 45)
    print("QUANT EXTREME AI — PAPER ENGINE V4")
    print("=" * 45)

    state = load_state()

    # FX must be available before trading calculations.
    fx = fetch_usd_to_eur()

    state["last_fx"] = fx

    print(f"USD/EUR: {fx:.8f}")
    print(f"Initial capital: {state['initial_cash']:.2f} EUR")
    print(f"Risk: {RISK_PERCENT:.2f}%")
    print(f"EVT quantile: {EVT_QUANTILE}")

    prices = {}

    for symbol in SYMBOLS:
        try:
            prices[symbol] = process_symbol(
                state,
                symbol,
                fx,
            )

            save_state(state)

        except Exception as error:
            print(
                f"ERROR {symbol}: "
                f"{type(error).__name__}: {error}"
            )

    equity = portfolio_value(
        state,
        prices,
        fx,
    )

    unrealized = (
        equity
        - state["cash"]
        - sum(
            position["quantity"]
            * position["entry"]
            * fx
            for position in state["positions"].values()
        )
    )

    print("\n========== PAPER PORTFOLIO ==========")
    print(f"Initial cash: {state['initial_cash']:.2f} EUR")
    print(f"Cash: {state['cash']:.2f} EUR")
    print(f"Realized PnL: {state['realized_pnl']:.2f} EUR")
    print(f"Unrealized PnL: {unrealized:.2f} EUR")
    print(f"Equity: {equity:.2f} EUR")
    print(f"Open positions: {len(state['positions'])}")
    print(f"Completed trades: {len(state['history'])}")
    print("=====================================")

    save_state(state)

    print("PAPER ENGINE V4 FINISHED")

    return state


if __name__ == "__main__":
    run()
