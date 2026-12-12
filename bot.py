
import sys
import traceback
from datetime import datetime, timezone

from quant_engine import (
    fetch_klines,
    build_horizon_returns,
    fit_evt_tails,
    generate_hybrid_signal,
)

from telegram_alert import send_telegram_message


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVAL = "1m"
CANDLE_LIMIT = 720
HORIZON = 5
EVT_QUANTILE = 0.95


def analyze_symbol(symbol):
    df = fetch_klines(symbol, INTERVAL, CANDLE_LIMIT)

    if df is None or len(df) < 250:
        raise ValueError(f"{symbol}: insufficient market data")

    # Ostatnia świeca może być niezamknięta.
    df = df.iloc[:-1].copy()

    returns = build_horizon_returns(df, HORIZON)
    model = fit_evt_tails(returns, quantile=EVT_QUANTILE)
    signal = generate_hybrid_signal(df, model)

    return signal


def run_bot():
    print("QUANT EXTREME AI – START")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for symbol in SYMBOLS:
        print(f"\nAnaliza: {symbol}")

        try:
            signal = analyze_symbol(symbol)

            direction = signal["signal"]
            price = signal.get("price", 0.0)
            atr = signal.get("atr", 0.0)

            print("Sygnał:", direction)
            print("Cena:", price)

            if direction != "LONG":
                print("Brak sygnału kupna Spot.")
                continue

            if price <= 0 or atr <= 0:
                raise ValueError("Invalid price or ATR")

            distance = max(atr, price * 0.001)
            stop = price - distance
            target = price + distance * 2

            message = (
                "🚨 QUANT EXTREME AI\n\n"
                f"Para: {symbol}\n"
                f"Sygnał: LONG\n"
                f"Cena: {price:.8f}\n"
                f"Entry PAPER: {price:.8f}\n"
                f"Stop Loss: {stop:.8f}\n"
                f"Take Profit: {target:.8f}\n"
                f"RSI: {signal.get('rsi', 0):.2f}\n"
                f"ATR: {atr:.8f}\n"
                f"Powód: {signal['reason']}\n"
                f"Czas: {now}\n\n"
                "TRYB: PAPER – bez prawdziwych zleceń"
            )

            if not send_telegram_message(message):
                print(f"Telegram error for {symbol}")

        except Exception as error:
            print(f"ERROR {symbol}: {error}")

    print("\nQUANT EXTREME AI – FINISHED")


if __name__ == "__main__":
    try:
        run_bot()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

