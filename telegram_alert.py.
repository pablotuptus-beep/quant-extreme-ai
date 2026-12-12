
import os
import requests


def send_telegram_message(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("Brak konfiguracji Telegram")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    try:
        response = requests.post(
            url,
            data={
                "chat_id": chat_id,
                "text": message
            },
            timeout=15
        )
        response.raise_for_status()
        return response.json().get("ok", False)

    except requests.RequestException as error:
        print(f"Telegram error: {error}")
        return False
