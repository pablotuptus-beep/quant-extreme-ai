
import traceback

from paper_engine import run as run_paper_engine
from telegram_alert import send_telegram_message


def run_bot():
    print("QUANT EXTREME AI — START")

    state = run_paper_engine()

    message = (
        "🤖 QUANT EXTREME AI\n\n"
        "Analiza PAPER zakończona.\n"
        f"Kapitał początkowy: {state['initial_cash']:.2f} EUR\n"
        f"Gotówka: {state['cash']:.2f} EUR\n"
        f"Wynik zrealizowany: {state['realized_pnl']:+.2f} EUR\n"
        f"Otwarte pozycje: {len(state['positions'])}\n\n"
        "TRYB: PAPER — bez prawdziwych zleceń"
    )

    if not send_telegram_message(message):
        print("Telegram notification failed")

    print("QUANT EXTREME AI — FINISHED")


if __name__ == "__main__":
    try:
        run_bot()
    except Exception:
        traceback.print_exc()
        raise

