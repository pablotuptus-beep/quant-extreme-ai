
import json
import os
import tempfile
from datetime import datetime, timezone

import pandas as pd

from quant_engine import (
    fetch_klines,
    build_horizon_returns,
    fit_evt_tails,
    generate_hybrid_signal,
    calculate_indicators,
)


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


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def default_state():
    return {
        "version": 2,
        "initial_cash": INITIAL_CASH,
        "cash": INITIAL_CASH,
        "realized_pnl": 0.0,
        "positions": {},
        "history": [],
        "last_processed": {},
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
        raise ValueError("Invalid positions data")

    if not isinstance(state["history"], list):
        raise ValueError("Invalid history data")

    state.setdefault("initial_cash", INITIAL_CASH)
    state.setdefault("created_at", now_utc())
    state.setdefault("updated_at", now_utc())
    state["version"] = 2

    return state


def save_state(state):
    state["updated_at"] = now_utc()

    directory = os.path.dirname(os.path.abspath(STATE_FILE))

    fd, temp_path = tempfile.mkstemp(
        prefix="paper_state_",
        suffix=".tmp",
        dir=directory,
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(state, file, indent=2, ensure_ascii=False)

        os.replace(temp_path, STATE_FILE)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def analyze_symbol(symbol):
    df = fetch_klines(
        symbol,
        interval=INTERVAL,
        limit=CANDLE_LIMIT,
    )

    if df is None or len(df) < 250:
        raise ValueError(f"{symbol}: insufficient market data")

    # Pomijamy potencjalnie otwartą świecę.
    closed = df.iloc[:-1].copy().reset_index(drop=True)

    if len(closed) < 250:
        raise ValueError(f"{symbol}: insufficient closed candles")

    returns = build_horizon_returns(
        closed,
        horizon_minutes=HORIZON,
    )

    model = fit_evt_tails(
        returns,
        quantile=EVT_QUANTILE,
    )

    signal = generate_hybrid_signal(closed, model)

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
    }


def close_position(state, symbol, position, exit_price, reason):
    entry = position["entry"]
    quantity = position["quantity"]

    gross_pnl = (exit_price - entry) * quantity

    entry_fee = position["entry_fee"]
    exit_fee = exit_price * quantity * FEE_RATE

    net_pnl = gross_pnl - entry_fee - exit_fee

    proceeds = exit_price * quantity - exit_fee

    state["cash"] += proceeds
    state["realized_pnl"] += net_pnl

    state["history"].append({
        "symbol": symbol,
        "direction": "LONG",
        "entry_time": position["entry_time"],
        "exit_time": now_utc(),
        "entry": round(entry, 8),
        "exit": round(exit_price, 8),
        "quantity": round(quantity, 10),
        "gross_pnl_eur": round(gross_pnl, 4),
        "pnl_eur": round(net_pnl, 4),
        "reason": reason,
        "fees_eur": round(entry_fee + exit_fee, 4),
    })

    del state["positions"][symbol]

    print(
        f"CLOSE {symbol}: {reason} | "
        f"net PnL={net_pnl:.2f} EUR"
    )


def check_position_candle(state, symbol, position, candle):
    low = float(candle["low"])
    high = float(candle["high"])
    open_price = float(candle["open"])

    hit_sl = low <= position["stop"]
    hit_tp = high >= position["target"]

    # Gdy oba poziomy zostały dotknięte,
    # przyjmujemy konserwatywnie SL.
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
        )
        return True

    return False


def open_position(state, symbol, price, atr, candle_time):
    if price <= 0 or atr <= 0:
        return

    if len(state["positions"]) >= MAX_POSITIONS:
        return

    if symbol in state["positions"]:
        return

    risk_budget = state["cash"] * RISK_PERCENT / 100.0

    stop_distance = max(
        atr * STOP_ATR_MULTIPLIER,
        price * 0.001,
    )

    stop = price - stop_distance
    target = price + stop_distance * TARGET_R_MULTIPLIER

    if stop <= 0:
        return

    # Ryzyko uwzględnia prowizję wejścia i wyjścia.
    risk_per_unit = (
        stop_distance
        + price * FEE_RATE
        + stop * FEE_RATE
    )

    quantity_by_risk = risk_budget / risk_per_unit

    # Spot: nie wykorzystujemy więcej gotówki niż dostępna.
    quantity_by_cash = state["cash"] / (
        price * (1 + FEE_RATE)
    )

    quantity = min(
        quantity_by_risk,
        quantity_by_cash,
    )

    if quantity <= 0:
        return

    notional = quantity * price
    entry_fee = notional * FEE_RATE
    total_cost = notional + entry_fee

    if total_cost > state["cash"]:
        return

    state["cash"] -= total_cost

    state["positions"][symbol] = {
        "direction": "LONG",
        "entry": price,
        "quantity": quantity,
        "notional": notional,
        "entry_fee": entry_fee,
        "stop": stop,
        "target": target,
        "entry_time": candle_time,
    }

    print(
        f"OPEN {symbol}: "
        f"entry={price:.8f} "
        f"SL={stop:.8f} "
        f"TP={target:.8f} "
        f"quantity={quantity:.8f}"
    )


def process_symbol(state, symbol):
    market = analyze_symbol(symbol)
    df = market["df"]

    last_processed = state["last_processed"].get(symbol)

    if last_processed:
        last_time = pd.Timestamp(last_processed)

        if last_time.tzinfo is None:
            last_time = last_time.tz_localize("UTC")
        else:
            last_time = last_time.tz_convert("UTC")

        df = df[
            pd.to_datetime(df["open_time"], utc=True) > last_time
        ].copy()

    if df.empty:
        print(f"{symbol}: no new candles")
        return market["price"]

    print(
        f"{symbol}: {market['signal']} | "
        f"price={market['price']:.8f} | "
        f"RSI={market['rsi']:.2f}"
    )

    had_position = symbol in state["positions"]

    if had_position:
        position = state["positions"][symbol]

        for _, candle in df.iterrows():
            candle_time = pd.Timestamp(
                candle["open_time"]
            ).isoformat()

            if candle_time <= position["entry_time"]:
                continue

            closed = check_position_candle(
                state,
                symbol,
                position,
                candle,
            )

            if closed:
                break

    else:
        latest = df.iloc[-1]

        latest_time = pd.Timestamp(
            latest["open_time"]
        ).isoformat()

        original_latest = market["df"].iloc[-1]

        original_latest_time = pd.Timestamp(
            original_latest["open_time"]
        ).isoformat()

        if latest_time == original_latest_time:
            if market["signal"] == "LONG":
                open_position(
                    state,
                    symbol,
                    market["price"],
                    market["atr"],
                    latest_time,
                )

    latest_time = pd.Timestamp(
        market["df"].iloc[-1]["open_time"]
    ).isoformat()

    state["last_processed"][symbol] = latest_time

    return market["price"]


def portfolio_value(state, prices=None):
    equity = state["cash"]

    if prices is None:
        prices = {}

    for symbol, position in state["positions"].items():
        mark_price = prices.get(
            symbol,
            position["entry"],
        )

        equity += position["quantity"] * mark_price

    return equity


def run():
    print("QUANT EXTREME AI — PAPER ENGINE START")

    state = load_state()
    prices = {}

    for symbol in SYMBOLS:
        try:
            prices[symbol] = process_symbol(
                state,
                symbol,
            )

            save_state(state)

        except Exception as error:
            print(f"ERROR {symbol}: {error}")

    equity = portfolio_value(state, prices)

    print("\nPAPER PORTFOLIO")
    print(f"Initial cash: {state['initial_cash']:.2f} EUR")
    print(f"Cash: {state['cash']:.2f} EUR")
    print(f"Realized PnL: {state['realized_pnl']:.2f} EUR")
    print(f"Equity: {equity:.2f} EUR")
    print(f"Open positions: {len(state['positions'])}")

    save_state(state)

    print("PAPER ENGINE FINISHED")

    return state


if __name__ == "__main__":
    run()

