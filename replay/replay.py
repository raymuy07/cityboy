"""
Replays the real alerts of March-June 2026 through the live bot code.

    python replay/replay.py

Every message goes through bot.CityBoy in order, with fake Telegram clients and
a clock that follows the messages. Maps are downloaded once from the public
channel page into replay/images/.

Telegram keeps only the final version of each map, so this cannot show what the
bot would have said while a map was still changing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import alerts  # noqa: E402
import bot  # noqa: E402
import inference  # noqa: E402

IMAGES = HERE / "images"
# Maps from before this date were available when the model was trained.
TRAINING_CUTOFF = "2026-03-27T12"


def fetch_image(message_id: int) -> None:
    page = urllib.request.urlopen(
        f"https://t.me/s/tzevaadomm?before={message_id + 1}", timeout=30).read().decode()
    block = page.split(f'data-post="tzevaadomm/{message_id}"')[1]
    url = re.search(r"message_photo_wrap.*?background-image:url\('([^']+)'\)", block, re.S)[1]
    (IMAGES / f"{message_id}.jpg").write_bytes(urllib.request.urlopen(url, timeout=30).read())
    time.sleep(0.3)


class User:
    async def download_media(self, photo, file):
        shutil.copy(IMAGES / f"{photo.id}.jpg", file)


class Bot:
    def __init__(self):
        self.sent, self.edits, self.deleted = 0, 0, 0

    async def send_file(self, *_, **__):
        self.sent += 1
        return NS(id=self.sent)

    async def send_message(self, *_, **__):
        return NS(id=0)

    async def edit_message(self, *_, **__):
        self.edits += 1

    async def delete_messages(self, *_):
        self.deleted += 1


async def replay(messages: list[dict], data_dir: Path):
    clock = NS(now=0.0)
    notices, finished, telegram = [], [], Bot()
    app = bot.CityBoy(User(), telegram, "@replay", inference.predict, data_dir,
                      notices.append, now=lambda: clock.now, quiet=0, max_wait=0)
    for m in messages:
        date = datetime.fromisoformat(m["date"])
        clock.now = date.timestamp()
        media = NS(photo=NS(id=m["id"])) if m["photo"] else None
        await app.on_message(NS(id=m["id"], date=date, message=m["text"], media=media))
        alert = app.alert
        if alert and alert.task:
            await alert.task
        if alert and alert not in finished:
            finished.append(alert)
    return finished, notices, telegram


def outcomes(data_dir: Path) -> dict[int, bool]:
    found = {}
    for file in (data_dir / "alerts").glob("*/history.jsonl"):
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["kind"] == "outcome":
                found[int(file.parent.name)] = row["siren"]
    return found


def score(name: str, rows: list) -> None:
    def n(said, siren):
        return sum(1 for _, d, s in rows if d.siren_likely == said and s == siren)
    print(f"{name:30} alerts {len(rows):3} | correct red {n(True, True):3} | "
          f"correct green {n(False, False):2} | false alarm {n(True, False):2} | "
          f"MISSED SIREN {n(False, True)}")


def main() -> None:
    logging.disable(logging.CRITICAL)
    messages = [json.loads(line) for line in
                (HERE / "messages.jsonl").read_text(encoding="utf-8").splitlines()]
    IMAGES.mkdir(exist_ok=True)
    missing = [m["id"] for m in messages if m["photo"] and alerts.is_prealert(m["text"])
               and not (IMAGES / f"{m['id']}.jpg").exists()]
    if missing:
        print(f"Downloading {len(missing)} maps ...")
        for message_id in missing:
            fetch_image(message_id)

    with tempfile.TemporaryDirectory() as tmp:
        finished, notices, telegram = asyncio.run(replay(messages, Path(tmp)))
        ended = outcomes(Path(tmp))

    rows = [(a, a.decision, ended.get(a.first_id, False)) for a in finished]
    print(f"{len(messages)} messages, {len(finished)} alerts for the center, "
          f"{telegram.sent} posts, {telegram.edits} quiet updates, {len(notices)} owner notices")
    for notice in notices:
        print("  notice:", notice[:150].replace("\n", " "))
    print(f"No all-clear or siren seen for: "
          f"{[a.first_id for a in finished if a.first_id not in ended]}\n")

    cutoff = datetime.fromisoformat(TRAINING_CUTOFF + ":00:00+00:00").timestamp()
    score("All", rows)
    score("Before the cutoff (trained on)", [r for r in rows if r[0].started < cutoff])
    score("After the cutoff (new to it)", [r for r in rows if r[0].started >= cutoff])
    print("\nChanged by the Sharon rule:")
    for a, d, siren in rows:
        if d.reason not in ("v1", "v3-agree", "v3-flip", "v3-uncertain"):
            print(f"  {a.first_id} {d.reason} -> {d.probability:g}%, siren: {siren}")
    missed = [a.first_id for a, d, s in rows if s and not d.siren_likely]
    if missed:
        print("\nMISSED SIRENS:", missed)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
