"""
Messages to the bot's owner, and the optional outside health check.

Uses only the standard library and its own connection, so it still works when
the bot itself is broken.

    python notify.py "some text"
    python notify.py --not-twice "some text"   skip if a notice went out recently
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path

log = logging.getLogger("cityboy.notify")
BASE = Path(__file__).resolve().parent
LAST_SENT = BASE / "data" / "last_notice"


def send(text: str) -> None:
    """Send a private Telegram message to TELEGRAM_NOTIFY_CHAT_ID."""
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat = os.environ["TELEGRAM_NOTIFY_CHAT_ID"]
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=json.dumps({"chat_id": chat, "text": text[:4000]}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=10).close()
    except Exception as error:
        # The URL holds the token, so never let the original error reach the log.
        raise RuntimeError(f"Telegram notice failed: {type(error).__name__} "
                           f"{getattr(error, 'code', '')}".strip()) from None


def send_quietly(text: str, at_most_every: float = 0) -> bool:
    """Like send, but never raises, and can skip repeats during a crash loop."""
    try:
        if at_most_every and time.time() - LAST_SENT.stat().st_mtime < at_most_every:
            return False
    except OSError:
        pass
    try:
        send(text)
        LAST_SENT.parent.mkdir(exist_ok=True)
        LAST_SENT.touch()
        return True
    except Exception as error:
        log.error("%s", error)
        return False


def ping_healthcheck() -> None:
    """Tell an outside service we are alive. It alerts you when the pings stop,
    which is the only way to hear about a dead machine or lost internet."""
    url = os.environ.get("HEALTHCHECK_URL")
    if not url:
        return
    try:
        urllib.request.urlopen(url, timeout=10).close()
    except Exception as error:
        log.warning("Health check ping failed: %s", type(error).__name__)


if __name__ == "__main__":
    for line in (BASE / ".env").read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and not name.lstrip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("'\""))
    words = sys.argv[1:]
    not_twice = words[:1] == ["--not-twice"]
    text = " ".join(words[not_twice:]) or "Test from City Boy"
    sent = send_quietly(text, at_most_every=1800 if not_twice else 0)
    sys.exit(0 if sent or not_twice else 1)
