"""
Log the listening account in to Telegram again. Stop the bot first.

    python login.py

Asks for the phone number, the code Telegram sends to the account's app, and the
two-step password if there is one. The old session is replaced only on success.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from telethon import TelegramClient

BASE = Path(__file__).resolve().parent
NEW = BASE / "cityboy_listener_new.session"


async def main() -> None:
    load_dotenv(BASE / ".env")
    NEW.unlink(missing_ok=True)
    client = TelegramClient(str(NEW), int(os.environ["TELEGRAM_API_ID"]),
                            os.environ["TELEGRAM_API_HASH"])
    try:
        # Without a bot token option, so the listener can't become a bot by mistake.
        await client.start(phone=lambda: input("Phone number, like +9725...: ").strip())
        if (await client.get_me()).bot:
            raise SystemExit("That was a bot login. Run again with your phone number.")
        await client.get_messages("@tzevaadomm", limit=1)
    finally:
        await client.disconnect()
    NEW.chmod(0o600)
    NEW.replace(BASE / "cityboy_listener.session")
    print("\nLogged in, and the alert channel is readable.")


if __name__ == "__main__":
    asyncio.run(main())
