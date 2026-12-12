
from datetime import datetime
from zoneinfo import ZoneInfo
import traceback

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
        raise ValueError("Za mało danych rynkowych")

    df = df.iloc[:-1].copy()

    returns = build_horizon_returns(
        df,
        horizon_minutes=HORIZON,
    )

    model = fit_evt_tails(
        returns,
        quantile=EVT_QUANTILE,
    )

    return generate_hybrid_signal(df, model)


def run_daily_report():
    now = datetime.now(ZoneInfo("Europe/Berlin"))

    # Raport wysyłamy tylko o 20:00 czasu niemieckiego.
    if now.hour != 20:
        print(f"Nie jest 20:00 w Niemczech. Teraz: {now:%H:%M}")
        return

    lines = [
        "📊 QUANT EXTREME AI",
        "RAPORT DZIENNY",
        f"Data: {now:%d.%m.%Y}",
        f"Godzina: {now:%H:%M} (Niemcy)",
        "",
        "TRYB: PAPER – bez prawdziwych zleceń",
        "",
    ]

    for symbol in SYMBOLS:
        try:
            result = analyze_symbol(symbol)

            lines.extend([
                f"🪙 {symbol}",
                f"Cena: {result.get('price', 0):.8f}",
                f"Sygnał: {result.get('signal', 'WAIT')}",
                f"RSI: {result.get('rsi', 0):.2f}",
                f"ATR: {result.get('atr', 0):.8f}",
                f"Powód: {result.get('reason', 'Brak danych')}",
                "",
            ])

        except Exception as error:
            print(f"ERROR {symbol}: {error}")
            lines.extend([
                f"⚠️ {symbol}: nie udało się przeprowadzić analizy",
                "",
            ])

    lines.append("Koniec raportu.")
    message = "\n".join(lines)

    if not send_telegram_message(message):
        raise RuntimeError("Nie udało się wysłać raportu Telegram")

    print("Raport dzienny wysłany.")


if __name__ == "__main__":
    try:
        run_daily_report()
    except Exception:
        traceback.print_exc()
        raise
