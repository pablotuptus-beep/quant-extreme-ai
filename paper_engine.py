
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
FEE_RATE = 0.001  # 0,1% na każdą stronę


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def default_state():
    return {
        "version": 1,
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

    # Kraken's final candle may still be open.
    closed = df.iloc[:-1].copy().reset_index(drop=True)

    if len(closed) < 250:
        raise ValueError(f"{symbol}: insufficient closed candles")

    candle = closed.iloc[-1]
    candle_time = pd.Timestamp(candle["open_time"]).isoformat()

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
    atr = float(indicators["atr"].iloc[-1])

    return {
        "time": candle_time,
        "open": float(candle["open"]),
        "high": float(candle["high"]),
        "low": float(candle["low"]),
        "close": float(candle["close"]),
        "atr": atr,
        "signal": signal.get("signal", "WAIT"),
        "reason": signal.get("reason", ""),
        "rsi": float(signal.get("rsi", 0.0)),
    }


def close_position(state, symbol, position, exit_price, reason):
    entry = position["entry"]
    quantity = position["quantity"]

    gross_pnl = (exit_price - entry) * quantity
    exit_fee = exit_price * quantity * FEE_RATE
    pnl = gross_pnl - exit_fee

    proceeds = exit_price * quantity - exit_fee

    state["cash"] += proceeds
    state["realized_pnl"] += pnl

    state["history"].append({
        "symbol": symbol,
        "direction": "LONG",
        "entry_time": position["entry_time"],
        "exit_time": now_utc(),
        "entry": round(entry, 8),
        "exit": round(exit_price, 8),
        "quantity": round(quantity, 10),
        "pnl_eur": round(pnl, 4),
        "reason": reason,
        "fees_eur": round(position["entry_fee"] + exit_fee, 4),
    })

    del state["positions"][symbol]

    print(
        f"CLOSE {symbol}: {reason}, "
        f"PnL={pnl:.2f} EUR"
    )


def process_symbol(state, symbol):
    market = analyze_symbol(symbol)

    candle_time = market["time"]

    if state["last_processed"].get(symbol) == candle_time:
        print(f"{symbol}: candle already processed")
        return

    state["last_processed"][symbol] = candle_time

    price = market["close"]
    high = market["high"]
    low = market["low"]
    atr = market["atr"]

    print(
        f"{symbol}: {market['signal']} | "
        f"price={price:.8f} | RSI={market['rsi']:.2f}"
    )

    position = state["positions"].get(symbol)

    # Check an existing position first.
    if position is not None:
        hit_sl = low <= position["stop"]
        hit_tp = high >= position["target"]

        # Conservative assumption if both levels were touched
        # inside the same candle: stop loss is considered first.
        if hit_sl:
            close_position(
                state,
                symbol,
                position,
                position["stop"],
                "STOP LOSS",
            )
        elif hit_tp:
            close_position(
                state,
                symbol,
                position,
                position["target"],
                "TAKE PROFIT",
            )

        return

    # Spot PAPER: LONG only.
    if market["signal"] != "LONG":
        return

    if atr <= 0 or price <= 0:
        print(f"{symbol}: invalid price or ATR")
        return

    if len(state["positions"]) >= MAX_POSITIONS:
        print("Maximum number of open positions reached")
        return

    risk_budget = state["cash"] * RISK_PERCENT / 100.0
    stop_distance = max(atr * STOP_ATR_MULTIPLIER, price * 0.001)

    stop = price - stop_distance
    target = price + stop_distance * TARGET_R_MULTIPLIER

    if stop <= 0:
        return

    # Quantity is limited by both the risk budget and available cash.
    quantity_by_risk = risk_budget / stop_distance
    quantity_by_cash = state["cash"] / (
        price * (1 + FEE_RATE)
    )

    quantity = min(quantity_by_risk, quantity_by_cash)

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
        f"OPEN {symbol}: entry={price:.8f}, "
        f"SL={stop:.8f}, TP={target:.8f}, "
        f"quantity={quantity:.8f}"
    )


def run():
    print("QUANT EXTREME AI — PAPER ENGINE START")

    state = load_state()

    for symbol in SYMBOLS:
        try:
            process_symbol(state, symbol)
            save_state(state)

        except Exception as error:
            print(f"ERROR {symbol}: {error}")

    print("\nPAPER PORTFOLIO")
    print(f"Cash: {state['cash']:.2f} EUR")
    print(f"Realized PnL: {state['realized_pnl']:.2f} EUR")
    print(f"Open positions: {len(state['positions'])}")

    save_state(state)

    print("PAPER ENGINE FINISHED")


if __name__ == "__main__":
    run()
