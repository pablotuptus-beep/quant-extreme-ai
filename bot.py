
from paper_engine import load_state, run
from telegram_alert import send_telegram_message


def format_price(value):
    if value is None:
        return "—"

    try:
        return f"{float(value):.8f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "—"


def build_notifications(before, after):
    messages = []

    old_positions = before.get("positions", {})
    new_positions = after.get("positions", {})

    old_history = before.get("history", [])
    new_history = after.get("history", [])

    # OTWARCIE POZYCJI
    for symbol, position in new_positions.items():
        if symbol not in old_positions:
            messages.append(
                "🟢 OTWARCIE POZYCJI — PAPER\n"
                f"Symbol: {symbol}\n"
                f"Kierunek: {position.get('direction', 'LONG')}\n"
                f"Wejście: {format_price(position.get('entry'))}\n"
                f"Stop Loss: {format_price(position.get('stop'))}\n"
                f"Take Profit: {format_price(position.get('target'))}\n"
                f"Ilość: {format_price(position.get('quantity'))}"
            )

    # ZAMKNIĘCIE POZYCJI
    closed_trades = new_history[len(old_history):]

    for trade in closed_trades:
        pnl = float(trade.get("pnl_eur", 0))
        result = "ZYSK" if pnl >= 0 else "STRATA"

        messages.append(
            "🔴 ZAMKNIĘCIE POZYCJI — PAPER\n"
            f"Symbol: {trade.get('symbol', 'UNKNOWN')}\n"
            f"Kierunek: {trade.get('direction', 'LONG')}\n"
            f"Powód: {trade.get('reason', 'UNKNOWN')}\n"
            f"Wejście: {format_price(trade.get('entry'))}\n"
            f"Wyjście: {format_price(trade.get('exit'))}\n"
            f"Wynik netto: {pnl:+.2f} EUR ({result})\n"
            f"Prowizje: {float(trade.get('fees_eur', 0)):.2f} EUR"
        )

    return messages


def main():
    print("QUANT EXTREME AI — TELEGRAM BOT START")

    try:
        before = load_state()
        after = run()

        notifications = build_notifications(before, after)

        if not notifications:
            print("Brak nowych transakcji. Telegram bez powiadomienia.")
            return

        message = (
            "🤖 QUANT EXTREME AI\n"
            "━━━━━━━━━━━━━━━━━━\n\n"
            + "\n\n━━━━━━━━━━━━━━━━━━\n\n".join(notifications)
            + "\n\n━━━━━━━━━━━━━━━━━━\n"
            f"Gotówka: {after['cash']:.2f} EUR\n"
            f"Wynik zrealizowany: {after['realized_pnl']:+.2f} EUR\n"
            f"Otwarte pozycje: {len(after['positions'])}\n"
            "TRYB: PAPER — bez prawdziwych zleceń"
        )

        sent = send_telegram_message(message)

        if sent:
            print("Telegram: powiadomienie wysłane.")
        else:
            print("Telegram: nie udało się wysłać powiadomienia.")

    except Exception as error:
        print(f"KRYTYCZNY BŁĄD BOT: {error}")
        raise

    print("QUANT EXTREME AI — BOT FINISHED")


if __name__ == "__main__":
    main()

