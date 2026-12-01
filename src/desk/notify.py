"""Telegram delivery for the decision desk."""

from __future__ import annotations

import os

import requests

API = "https://api.telegram.org/bot{token}/sendMessage"


def credentials(token: str | None = None, chat_id: str | None = None) -> tuple[str, str]:
    token = token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        raise RuntimeError(
            "Telegram non configurato: imposta TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID "
            "oppure passa --token e --chat"
        )
    return token, chat_id


def send(text: str, token: str | None = None, chat_id: str | None = None, retries: int = 3) -> bool:
    token, chat_id = credentials(token, chat_id)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                API.format(token=token),
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                return True
            last = RuntimeError(f"telegram {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:  # noqa: BLE001 - network layer
            last = exc
        if attempt < retries - 1:
            import time

            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"invio Telegram fallito: {last}")


def configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))
