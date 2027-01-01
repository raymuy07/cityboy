"""
CityBoy live listener.

Watches the source channel, predicts whether a pre-alert ends in a siren in
central Tel Aviv, and posts the prediction. The source edits its map in place as
areas are added, so each alert is tracked until it ends.

    python bot.py             run for real
    python bot.py --dry-run   listen for real, but only log what would be posted
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import alerts
import notify

log = logging.getLogger("cityboy")

BASE = Path(__file__).resolve().parent
SOURCE_CHANNEL = "@tzevaadomm"

QUIET_SECONDS = 10        # post once the map has been still for this long...
MAX_WAIT_SECONDS = 20     # ...but never sit on a change longer than this
SAME_ALERT_SECONDS = 300  # a new pre-alert this soon after the last change joins it
ALERT_EXPIRY_SECONDS = 3600
STALE_MESSAGE_SECONDS = 600  # ignore edits to, and backlog of, older messages
DOWNLOAD_TIMEOUT = 15
SEND_ATTEMPTS = 3

POLL_SECONDS = 30         # safety net for updates Telegram never delivered
MAX_FAILED_POLLS = 6
HANG_SECONDS = 300        # no successful poll for this long: exit and be restarted
DOWN_NOTICE_SECONDS = 180


# ---------------------------------------------------------------------------
# Post texts
# ---------------------------------------------------------------------------

def prediction_text(title: str, decision: alerts.Decision) -> str:
    emoji = "🔴" if decision.siren_likely else "🟢"
    verdict = "סיכוי גבוה לאזעקה!" if decision.siren_likely else "כנראה אזעקת שווא"
    return (
        f"<b>{title}</b>\n\n"
        f"{emoji} {emoji} {emoji}\n"
        f"סיכוי לאזעקה בתל אביב: <b>{decision.probability:g}%</b>\n"
        f"מסקנה: <b>{verdict}</b>\n\n"
        "<b>תזכורת: המידע מבוסס על אלגוריתם למידת מכונה ואינו מהווה תחליף להתרעה "
        "רשמית, יש להישמע אך ורק להוראות פיקוד העורף!</b>"
    )


def confirmation_text(probability: float, predicted: bool, siren: bool) -> str:
    if predicted == siren:
        emoji = "✅"
        verdict = " :0 באמת הייתה אזעקה" if siren else "יאסס לא נכנסנו למקלט סתם, אבא אוהב."
    else:
        emoji = "❌"
        verdict = "שיט... היתה אזעקה בתל אביב" if siren else "רבי יקותיאל...שוב ירדנו סתם"
    return (
        f"{emoji} <b>אימות תוצאה</b>\n\n"
        f"חיזוי: <b>{probability:g}%</b> ({'כן' if predicted else 'לא'})\n"
        f"<b>{verdict}</b>"
    )


def post_title(text: str) -> str:
    return alerts.normalize(text).split("\n")[0].split("בעקבות")[0].strip()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class Version:
    message_id: int
    number: int
    text: str
    photo: asyncio.Task  # resolves to a Path, or None if the download failed


@dataclass
class Alert:
    first_id: int
    started: float
    last_change: float
    message_ids: set[int] = field(default_factory=set)
    version: Version | None = None     # newest
    waiting_since: float | None = None  # oldest change not yet posted
    post_id: int | None = None
    decision: alerts.Decision | None = None
    closed: bool = False
    task: asyncio.Task | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class CityBoy:
    """All the live logic. Clients, clock and model are passed in so it can be replayed."""

    def __init__(self, user, bot, out_channel, predict, data_dir: Path, tell_owner,
                 *, now=time.time, quiet=QUIET_SECONDS, max_wait=MAX_WAIT_SECONDS,
                 retry_delay=1.0):
        self.user = user
        self.bot = bot
        self.out_channel = out_channel
        self.predict = predict
        self.data_dir = Path(data_dir)
        self.tell_owner = tell_owner
        self.now = now
        self.quiet = quiet
        self.max_wait = max_wait
        self.retry_delay = retry_delay
        self.alert: Alert | None = None
        self._seen: dict[int, tuple] = {}       # message id -> last (text, photo id)
        self._versions: dict[int, int] = {}     # message id -> versions saved
        self._reported: set[str] = set()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._load_state()

    # --- incoming messages -------------------------------------------------

    async def on_message(self, message) -> None:
        """Handle a new, edited or polled message. Safe to call twice with the same one."""
        text = message.message or ""
        # Only a real attached map: message.photo would also return link previews.
        photo = getattr(message.media, "photo", None)
        key = (text, getattr(photo, "id", None))
        if self._seen.get(message.id) == key:
            return  # a reaction or a repeat, nothing actually changed
        tracked = (self.alert and not self.alert.closed
                   and message.id in self.alert.message_ids)
        if not tracked and self.now() - message.date.timestamp() > STALE_MESSAGE_SECONDS:
            return
        self._seen[message.id] = key
        if len(self._seen) > 2000:
            for old in sorted(self._seen)[:1000]:
                self._seen.pop(old), self._versions.pop(old, None)

        if alerts.is_prealert(text):
            await self._on_prealert(message, text, photo)
        elif alerts.is_event_end(text):
            if alerts.mentions_center(text):
                await self._close(message, siren=False)
        elif alerts.is_target_siren(text):
            await self._close(message, siren=True)
        elif alerts.looks_unfamiliar(text):
            await self._report(
                "unfamiliar:" + alerts.headline(text),
                f"I don't recognize this message and ignored it "
                f"(msg {message.id}):\n\n{text[:500]}")

    async def _on_prealert(self, message, text, photo) -> None:
        # Save every version, also without the center: alerts often start
        # elsewhere, and that beginning is what we want to learn from.
        version = self._record(message, text, photo)
        if alerts.wording_changed(text):
            await self._report(
                "wording:" + alerts.headline(text),
                f"The channel's alert wording changed. I still handled it, but "
                f"please check alerts.py (msg {message.id}):\n\n{text[:500]}")
        if not alerts.mentions_center(text):
            log.info("Pre-alert %s without the center, not posting", message.id)
            return

        now, alert = self.now(), self.alert
        if alert and message.id in alert.message_ids and alert.closed:
            return
        joins = alert and not alert.closed and (
            message.id in alert.message_ids
            or now - alert.last_change < SAME_ALERT_SECONDS)
        if not joins:
            alert = self.alert = Alert(first_id=message.id, started=now, last_change=now)
        alert.message_ids.add(message.id)
        alert.version = version
        alert.last_change = now
        if alert.waiting_since is None:
            alert.waiting_since = now
        log.info("Pre-alert %s v%d (%s): %s", message.id, version.number,
                 "update" if joins else "new alert", alerts.parse_regions(text))
        if alert.task is None or alert.task.done():
            alert.task = asyncio.create_task(self._settle_and_post(alert))

    # --- predicting and posting --------------------------------------------

    async def _settle_and_post(self, alert: Alert) -> None:
        try:
            while alert.waiting_since is not None and not alert.closed:
                due = min(alert.last_change + self.quiet,
                          alert.waiting_since + self.max_wait)
                delay = due - self.now()
                if delay > 0:
                    await asyncio.sleep(delay)
                    continue
                alert.waiting_since = None
                await self._post(alert, alert.version)
        except Exception as error:
            log.exception("Could not handle alert %s", alert.first_id)
            await self._tell(f"Failed on alert {alert.first_id}: {error!r}")

    async def _post(self, alert: Alert, version: Version) -> None:
        path = await version.photo
        model = None
        if path:
            try:
                model = await asyncio.to_thread(self.predict, path)
            except Exception:
                log.exception("Model failed on %s", path)
        if model is None:
            await self._tell(f"No model result for msg {version.message_id}, "
                             f"posting the cautious default.")
        regions = alerts.parse_regions(version.text)
        decision = alerts.decide(model, regions)
        log.info("Msg %s v%d: model=%s regions=%s -> %s", version.message_id,
                 version.number, model, regions, decision)
        self._note(version.message_id, "prediction", version=version.number, model=model,
                   probability=decision.probability, siren_likely=decision.siren_likely,
                   reason=decision.reason)
        caption = prediction_text(post_title(version.text), decision)

        async with alert.lock:
            if alert.closed:
                return  # the siren or the all-clear beat us to it
            same_verdict = alert.decision and (
                alert.decision.siren_likely == decision.siren_likely)
            if alert.post_id and same_verdict:
                try:  # quiet update, no new notification
                    await self.bot.edit_message(
                        self.out_channel, alert.post_id, caption,
                        file=str(path) if path else None, parse_mode="html")
                    alert.decision = decision
                    self._save_state()
                    return
                except Exception:
                    log.exception("Could not edit post %s, sending a new one", alert.post_id)

            # First post, or the verdict flipped: people need a notification.
            # Send before deleting, so there is never a moment with no post.
            old_post = alert.post_id
            sent = await self._send(caption, path)
            alert.post_id, alert.decision = sent.id, decision
            self._save_state()
            log.info("Posted %s", sent.id)
            if old_post:
                try:
                    await self.bot.delete_messages(self.out_channel, old_post)
                except Exception:
                    log.exception("Could not delete old post %s", old_post)

    async def _send(self, text: str, path: Path | None = None):
        for attempt in range(1, SEND_ATTEMPTS + 1):
            try:
                if path:
                    return await self.bot.send_file(
                        self.out_channel, str(path), caption=text, parse_mode="html")
                return await self.bot.send_message(self.out_channel, text, parse_mode="html")
            except Exception:
                log.exception("Send attempt %d failed", attempt)
                if attempt == SEND_ATTEMPTS:
                    raise
                await asyncio.sleep(attempt * self.retry_delay)

    async def _close(self, message, siren: bool) -> None:
        alert = self.alert
        if alert is None or alert.closed or message.id <= alert.first_id:
            return
        if self.now() - alert.started > ALERT_EXPIRY_SECONDS:
            return
        alert.closed = True
        async with alert.lock:  # let a post that is already going out finish
            log.info("Alert %s over: siren=%s (msg %s)", alert.first_id, siren, message.id)
            for message_id in alert.message_ids:
                self._note(message_id, "outcome", siren=siren, by_message=message.id)
            self._save_state()
            if alert.post_id is None:
                return
            try:
                await self._send(confirmation_text(
                    alert.decision.probability, alert.decision.siren_likely, siren))
            except Exception as error:
                await self._tell(f"Could not post the result: {error!r}")

    # --- telling the owner -------------------------------------------------

    async def _tell(self, text: str) -> None:
        log.warning("To owner: %s", text)
        try:
            await asyncio.to_thread(self.tell_owner, text)
        except Exception:
            log.exception("Could not reach the owner")

    async def _report(self, key: str, text: str) -> None:
        if key not in self._reported:
            self._reported.add(key)
            await self._tell(text)

    # --- saving to disk ----------------------------------------------------

    def _record(self, message, text, photo) -> Version:
        number = self._versions.get(message.id, 0) + 1
        folder = self.data_dir / "alerts" / str(message.id)
        while (folder / f"v{number}.jpg").exists():  # recorded before a restart
            number += 1
        self._versions[message.id] = number
        self._note(message.id, "version", version=number, text=text,
                   regions=alerts.parse_regions(text))
        path = folder / f"v{number}.jpg"
        return Version(message.id, number, text,
                       asyncio.create_task(self._download(message, photo, path)))

    async def _download(self, message, photo, path: Path) -> Path | None:
        if photo is None:
            return None
        try:
            await asyncio.wait_for(
                self.user.download_media(photo, file=str(path)), DOWNLOAD_TIMEOUT)
            if path.exists() and path.stat().st_size:
                return path
            log.error("Empty download for msg %s", message.id)
        except Exception:
            log.exception("Could not download the map of msg %s", message.id)
        return None

    def _note(self, message_id: int, kind: str, **fields) -> None:
        """One line per thing that happened to a pre-alert. Never fatal."""
        try:
            folder = self.data_dir / "alerts" / str(message_id)
            folder.mkdir(parents=True, exist_ok=True)
            at = datetime.fromtimestamp(self.now(), timezone.utc).isoformat()
            with open(folder / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": at, "kind": kind, **fields}, ensure_ascii=False) + "\n")
        except OSError:
            log.exception("Could not save history for msg %s", message_id)

    def _save_state(self) -> None:
        """Remember the open alert, so a restart neither reposts nor forgets it."""
        a = self.alert
        try:
            tmp = self.data_dir / "state.tmp"
            tmp.write_text(json.dumps({
                "first_id": a.first_id, "started": a.started, "last_change": a.last_change,
                "message_ids": sorted(a.message_ids), "post_id": a.post_id, "closed": a.closed,
                "decision": a.decision and vars(a.decision),
            }), encoding="utf-8")
            tmp.replace(self.data_dir / "state.json")
        except OSError:
            log.exception("Could not save state")

    def _load_state(self) -> None:
        try:
            s = json.loads((self.data_dir / "state.json").read_text(encoding="utf-8"))
            if self.now() - s["started"] > ALERT_EXPIRY_SECONDS:
                return
            self.alert = Alert(
                first_id=s["first_id"], started=s["started"], last_change=s["last_change"],
                message_ids=set(s["message_ids"]), post_id=s["post_id"], closed=s["closed"],
                decision=alerts.Decision(**s["decision"]) if s["decision"] else None)
            log.info("Resumed alert %s", s["first_id"])
        except FileNotFoundError:
            pass
        except Exception:
            log.exception("Ignoring unreadable state file")


# ---------------------------------------------------------------------------
# Staying alive
# ---------------------------------------------------------------------------

class Heartbeat:
    """Stamps a file after every healthy poll, and kills a process that hangs."""

    def __init__(self, path: Path):
        self.path = path
        self.last = time.monotonic()

    def down_for(self) -> float | None:
        try:
            return time.time() - float(self.path.read_text())
        except (OSError, ValueError):
            return None

    def beat(self) -> None:
        self.last = time.monotonic()
        try:
            self.path.write_text(str(time.time()))
        except OSError:
            log.exception("Could not write the heartbeat")

    def watch(self) -> None:
        def run():
            while True:
                time.sleep(15)
                if time.monotonic() - self.last > HANG_SECONDS:
                    log.critical("No healthy poll for %ds, exiting to be restarted", HANG_SECONDS)
                    logging.shutdown()
                    os._exit(1)
        threading.Thread(target=run, daemon=True, name="hang-watch").start()


async def poll_forever(app: CityBoy, user, heartbeat: Heartbeat, *, seconds=POLL_SECONDS,
                       max_failures=MAX_FAILED_POLLS) -> None:
    """Re-read the newest messages, catching updates that were never delivered.

    Also the real health check: if the channel can't be read, we are down, even
    if the process looks fine.
    """
    failures = 0
    while True:
        try:
            recent = await asyncio.wait_for(user.get_messages(SOURCE_CHANNEL, limit=30), 20)
        except Exception as error:
            failures += 1
            log.warning("Poll failed (%d/%d): %r", failures, max_failures, error)
            if failures >= max_failures:
                raise RuntimeError("Lost contact with the source channel") from error
        else:
            failures = 0
            for message in sorted(recent, key=lambda m: m.id):
                try:
                    await app.on_message(message)
                except Exception:
                    log.exception("Failed on msg %s", message.id)
            heartbeat.beat()
            await asyncio.to_thread(notify.ping_healthcheck)
        await asyncio.sleep(seconds)


class DryRunBot:
    """Stands in for the posting bot: logs instead of posting."""

    def __init__(self):
        self._id = 0

    async def _log(self, what, text=""):
        self._id += 1
        log.info("[dry run] %s:\n%s", what, text)
        return argparse.Namespace(id=self._id)

    async def send_file(self, _channel, _file, caption="", **_):
        return await self._log("would post with map", caption)

    async def send_message(self, _channel, text, **_):
        return await self._log("would post", text)

    async def edit_message(self, _channel, post_id, text, **_):
        return await self._log(f"would edit {post_id}", text)

    async def delete_messages(self, _channel, post_id):
        return await self._log(f"would delete {post_id}")


async def run(dry_run: bool) -> None:
    from telethon import TelegramClient, events

    import inference

    api_id = int(os.environ["TELEGRAM_API_ID"])
    api_hash = os.environ["TELEGRAM_API_HASH"]
    out_channel = os.environ["TELEGRAM_CHANNEL"]
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"]
    data_dir = BASE / "data"
    data_dir.mkdir(exist_ok=True)

    for version in inference.WEIGHTS:  # fail now, not during an alert
        inference.get_model(version)

    heartbeat = Heartbeat(data_dir / "heartbeat")
    down_for = heartbeat.down_for()
    heartbeat.watch()

    user = TelegramClient(str(BASE / "cityboy_listener"), api_id, api_hash)
    await user.connect()
    if not await user.is_user_authorized():
        raise RuntimeError("The Telegram user session is logged out. See README: Logging in again")

    if dry_run:
        bot = DryRunBot()
        tell_owner = lambda text: None  # _tell already logs it
    else:
        bot = TelegramClient(str(BASE / "cityboy_bot"), api_id, api_hash)
        await bot.start(bot_token=bot_token)
        tell_owner = notify.send

        @bot.on(events.NewMessage(pattern="/start"))
        async def on_start(event):
            await event.respond(
                "\u200F<b>חברה אנחנו עוברים לערוץ!</b>\n\n"
                "\u200F<b>https://t.me/cityboy_alerts</b>\n\n"
                "\u200Fמעכשיו כל ההתרעות יפורסמו שם.\n"
                "\u200Fתודה אהובים ",
                parse_mode="html")

    app = CityBoy(user, bot, out_channel, inference.predict, data_dir, tell_owner)

    async def handle(event):
        try:
            await app.on_message(event.message)
        except Exception as error:
            log.exception("Failed on msg %s", event.message.id)
            await app._tell(f"Failed on msg {event.message.id}: {error!r}")

    user.add_event_handler(handle, events.NewMessage(chats=SOURCE_CHANNEL))
    user.add_event_handler(handle, events.MessageEdited(chats=SOURCE_CHANNEL))

    log.info("Listening on %s, posting to %s%s", SOURCE_CHANNEL, out_channel,
             " (dry run)" if dry_run else "")
    if down_for is None or down_for > DOWN_NOTICE_SECONDS:
        gap = "" if down_for is None else f" It was down for about {down_for / 60:.0f} minutes."
        await app._tell(f"City Boy is up.{gap}")

    jobs = [asyncio.create_task(poll_forever(app, user, heartbeat)),
            asyncio.create_task(user.run_until_disconnected())]
    if not dry_run:
        jobs.append(asyncio.create_task(bot.run_until_disconnected()))
    done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
    for job in done:
        job.result()
    raise RuntimeError("Telegram disconnected")


def setup_logging() -> None:
    (BASE / "logs").mkdir(exist_ok=True)
    to_file = logging.handlers.RotatingFileHandler(
        BASE / "logs" / "cityboy.log", maxBytes=5_000_000, backupCount=10, encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO, handlers=[to_file, logging.StreamHandler()],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("telethon").setLevel(logging.WARNING)


def main(dry_run: bool = False) -> None:
    from dotenv import load_dotenv

    load_dotenv(BASE / ".env")
    setup_logging()
    try:
        asyncio.run(run(dry_run))
    except KeyboardInterrupt:
        log.info("Stopped by hand")
    except Exception as error:
        # Exit with an error so systemd or Docker starts us again.
        log.exception("City Boy stopped")
        if not dry_run:
            notify.send_quietly(f"City Boy stopped and should restart by itself: {error!r}",
                                at_most_every=1800)
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CityBoy live listener")
    parser.add_argument("--dry-run", action="store_true", help="log instead of posting")
    main(parser.parse_args().dry_run)
