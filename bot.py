
import sys
import traceback
from datetime import datetime, timezone

from quant_engine import (
    fetch_klines,
    build_horizon_returns,
    fit_evt_tails,
    generate_hybrid_signal,
    calculate_indicators,
)
from telegram_alert import send_telegram_message


def run_bot():
    print("QUANT EXTREME AI – START")

    # 1. Pobranie danych
    df = fetch_klines("BTCUSDT", "1m", 720)

    if len(df) < 250:
        raise ValueError("Za mało danych rynkowych")

    # 2. Pominięcie ostatniej, potencjalnie niezamkniętej świecy
    df = df.iloc[:-1].copy()

    # 3. Analiza zwrotów i EVT
    returns = build_horizon_returns(df, 5)
    model = fit_evt_tails(returns, quantile=0.95)

    # 4. Wygenerowanie sygnału
    signal = generate_hybrid_signal(df, model)
    indicators = calculate_indicators(df)

    last = indicators.iloc[-1]

    price = float(last["close"])
    atr = float(last["atr"])
    rsi = float(last["rsi"])

    print("Sygnał:", signal["signal"])
    print("Cena:", price)

    # 5. Bezpieczne sprawdzenie danych
    if signal["signal"] not in ["LONG", "SHORT"]:
        print("Brak potwierdzonego sygnału.")
        return

    if atr <= 0 or price <= 0:
        raise ValueError("Nieprawidłowe ATR lub cena")

    # 6. Obliczenie poziomów PAPER
    direction = signal["signal"]

    distance = max(atr, price * 0.001)

    if direction == "LONG":
        stop = price - distance
        target = price + distance * 2
    else:
        stop = price + distance
        target = price - distance * 2

    now = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    # 7. Powiadomienie Telegram
    message = (
        "🚨 QUANT EXTREME AI\n\n"
        f"Sygnał: {direction}\n"
        f"BTC/USDT: ${price:,.2f}\n"
        f"Entry PAPER: ${price:,.2f}\n"
        f"Stop Loss: ${stop:,.2f}\n"
        f"Take Profit: ${target:,.2f}\n"
        f"RSI: {rsi:.2f}\n"
        f"ATR: {atr:.2f}\n"
        f"Powód: {signal['reason']}\n"
        f"Czas: {now}\n\n"
        "TRYB: PAPER – bez prawdziwych zleceń"
    )

    if not send_telegram_message(message):
        raise RuntimeError("Nie udało się wysłać Telegrama")

    print("Powiadomienie wysłane.")


if __name__ == "__main__":
    try:
        run_bot()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
