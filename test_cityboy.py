"""Tests with fake Telegram clients. Nothing here touches the network.

    python -m unittest -v
"""

import asyncio
import json
import logging
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import alerts
import bot

logging.disable(logging.CRITICAL)

OLD = ("מבזק פיקוד העורף - התרעה מקדימה (01/03/2026 06:09)\n\nבעקבות זיהוי שיגורים, בדקות "
       "הקרובות צפויות להתקבל התרעות באזורים {}\nלרשימת הישובים המלאה\n\nצופר - צבע אדום")
NEW = OLD.replace("מבזק פיקוד העורף - ", "")
NO_SHARON = "ירושלים, יהודה, ים המלח, דן, ירקון, השפלה"
WITH_SHARON = "אילת, ערבה, שרון, דן, ירקון, השפלה, שומרון"
SIREN = "🔴 צבע אדום (08/06/2026) :\n05:56:\n• דן: תל אביב - מזרח, תל אביב - מרכז העיר (דקה וחצי)"
SIREN_CONTINUED = "• דן: תל אביב - דרום העיר ויפו, תל אביב - מרכז העיר"
END = "סיום אירוע (08/06/2026 06:06)\nהאירוע הסתיים באזורים ירושלים, דן, ירקון"
END_OLD = "עדכון פיקוד העורף - " + END

YES = {"is_tel_aviv": True, "probability": 88.0, "layer": "v3-agree"}
NO = {"is_tel_aviv": False, "probability": 0.17, "layer": "v1"}


class Rules(unittest.TestCase):
    def test_both_wordings(self):
        for text in (OLD, NEW):
            text = text.format(NO_SHARON)
            self.assertTrue(alerts.is_prealert(text))
            self.assertFalse(alerts.wording_changed(text))
            self.assertFalse(alerts.is_target_siren(text))
        for text in (END, END_OLD):
            self.assertTrue(alerts.is_event_end(text))
            self.assertFalse(alerts.is_prealert(text))

    def test_future_renaming_is_caught_by_the_other_phrase(self):
        text = NEW.format(NO_SHARON).replace("התרעה מקדימה", "אזהרה מוקדמת")
        self.assertTrue(alerts.is_prealert(text))
        self.assertTrue(alerts.wording_changed(text))

    def test_short_lebanon_warning_ignored(self):
        text = NEW.replace("מקדימה", "מקדימה קצרה \u2010 לבנון").format("קו העימות")
        self.assertFalse(alerts.is_prealert(text))

    def test_siren_lists(self):
        self.assertTrue(alerts.is_target_siren(SIREN))
        self.assertTrue(alerts.is_target_siren(SIREN_CONTINUED))

    def test_regions_keep_order_and_survive_formatting(self):
        want = ["אילת", "ערבה", "שרון", "דן", "ירקון", "השפלה", "שומרון"]
        text = NEW.format(WITH_SHARON)
        self.assertEqual(alerts.parse_regions(text), want)
        self.assertEqual(alerts.parse_regions(text.replace("\n", " ")), want)
        self.assertEqual(alerts.parse_regions("\u200f" + text.replace(" שרון", " \u200fשרון")), want)
        self.assertEqual(alerts.parse_regions(NEW.replace("באזורים", "באזור").format("דן")), ["דן"])
        self.assertIsNone(alerts.parse_regions("משהו אחר לגמרי"))

    def test_center_is_a_whole_word(self):
        self.assertTrue(alerts.mentions_center(NEW.format("לכיש, דן")))
        self.assertFalse(alerts.mentions_center(NEW.format("לכיש, ירדן, דניאל")))

    def test_decisions(self):
        plain, sharon = ["ירושלים", "דן"], ["דן", "שרון"]
        self.assertFalse(alerts.decide(NO, plain).siren_likely)
        self.assertEqual(alerts.decide(YES, plain).probability, 88.0)
        for model, regions in ((NO, sharon), (NO, None), (None, plain), (None, None)):
            d = alerts.decide(model, regions)
            self.assertEqual((d.siren_likely, d.probability), (True, 70.0))


class FakeUser:
    fail = False

    async def download_media(self, photo, file):
        if self.fail:
            raise ConnectionError("no photo")
        Path(file).write_text(photo.id)


class FakeBot:
    def __init__(self):
        self.calls, self.failures, self._id = [], 0, 100

    def _do(self, kind, text=""):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("telegram down")
        self._id += 1
        self.calls.append((kind, text))
        return NS(id=self._id)

    async def send_file(self, ch, file, caption, **_): return self._do("post", caption)
    async def send_message(self, ch, text, **_): return self._do("text", text)
    async def edit_message(self, ch, post, text, **_): return self._do("edit", text)
    async def delete_messages(self, ch, post): return self._do("delete")

    @property
    def kinds(self): return [k for k, _ in self.calls]


class Listener(unittest.IsolatedAsyncioTestCase):
    QUIET, MAX = 0.1, 0.25

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user, self.bot, self.owner = FakeUser(), FakeBot(), []
        self.results = {"yes": YES, "no": NO}
        self.app = self.make()

    def make(self):
        def predict(path):
            result = self.results[Path(path).read_text().split("#")[0]]
            if isinstance(result, Exception):
                raise result
            return result
        return bot.CityBoy(self.user, self.bot, "@out", predict, Path(self.tmp.name),
                           self.owner.append, quiet=self.QUIET, max_wait=self.MAX, retry_delay=0)

    def msg(self, id, text, photo=None, age=0):
        media = NS(photo=NS(id=photo)) if photo else None
        return NS(id=id, message=text, media=media,
                  date=datetime.fromtimestamp(time.time() - age, timezone.utc))

    async def settle(self): await asyncio.sleep(self.MAX + 0.15)

    async def test_green_then_all_clear(self):
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        await self.app.on_message(self.msg(2, END))
        self.assertEqual(self.bot.kinds, ["post", "text"])
        self.assertIn("🟢", self.bot.calls[0][1])
        self.assertIn("0.17%", self.bot.calls[0][1])
        self.assertIn("✅", self.bot.calls[1][1])

    async def test_7_april_is_no_longer_green(self):
        await self.app.on_message(self.msg(1, OLD.format(WITH_SHARON), "no"))
        await self.settle()
        await self.app.on_message(self.msg(2, SIREN))
        self.assertIn("🔴", self.bot.calls[0][1])
        self.assertIn("70%", self.bot.calls[0][1])
        self.assertIn("✅", self.bot.calls[1][1])

    async def test_endless_edits_cannot_hold_back_the_post(self):
        start, posted = time.monotonic(), None
        for i in range(12):
            await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), f"no#{i}"))
            await asyncio.sleep(0.05)
            if posted is None and self.bot.calls:
                posted = time.monotonic() - start
        self.assertIsNotNone(posted)
        self.assertLess(posted, self.MAX + 0.15)

    async def test_waits_for_quiet_before_first_post(self):
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "yes"))
        await asyncio.sleep(0.05)
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        self.assertEqual(self.bot.kinds, ["post"])
        self.assertIn("🟢", self.bot.calls[0][1])

    async def test_flip_posts_new_before_deleting_old(self):
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON + ", שרון"), "no#2"))
        await self.settle()
        self.assertEqual(self.bot.kinds, ["post", "post", "delete"])
        self.assertIn("🔴", self.bot.calls[1][1])

    async def test_same_verdict_updates_quietly(self):
        await self.app.on_message(self.msg(1, NEW.format(WITH_SHARON), "yes"))
        await self.settle()
        await self.app.on_message(self.msg(1, NEW.format(WITH_SHARON + ", בקעה"), "yes#2"))
        await self.settle()
        self.assertEqual(self.bot.kinds, ["post", "edit"])

    async def test_reactions_and_polling_do_not_repost(self):
        for _ in range(3):
            await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
            await self.settle()
        self.assertEqual(self.bot.kinds, ["post"])

    async def test_no_forecast_after_the_siren(self):
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.app.on_message(self.msg(2, SIREN))
        await self.settle()
        self.assertEqual(self.bot.calls, [])

    async def test_center_added_later(self):
        await self.app.on_message(self.msg(1, NEW.format("ירושלים, יהודה"), "no"))
        await self.settle()
        self.assertEqual(self.bot.calls, [])
        await self.app.on_message(self.msg(1, NEW.format("ירושלים, יהודה, דן"), "no#2"))
        await self.settle()
        self.assertEqual(self.bot.kinds, ["post"])
        saved = Path(self.tmp.name, "alerts", "1")
        self.assertTrue((saved / "v1.jpg").exists() and (saved / "v2.jpg").exists())
        kinds = [json.loads(x)["kind"] for x in
                 (saved / "history.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(kinds, ["version", "version", "prediction"])

    async def test_broken_photo_or_model_warns_instead_of_silence(self):
        self.user.fail = True
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        self.user.fail = False
        self.results["bad"] = RuntimeError("model")
        await self.app.on_message(self.msg(2, END))
        await self.app.on_message(self.msg(3, NEW.format(NO_SHARON), "bad"))
        await self.settle()
        self.assertEqual(self.bot.kinds, ["text", "text", "post"])
        self.assertTrue(all("70%" in self.bot.calls[i][1] for i in (0, 2)))
        self.assertEqual(len(self.owner), 2)

    async def test_send_retries(self):
        self.bot.failures = 2
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        self.assertEqual(self.bot.kinds, ["post"])

    async def test_failed_send_tells_owner(self):
        self.bot.failures = 3
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        self.assertEqual(self.bot.kinds, [])
        self.assertEqual(len(self.owner), 1)

    async def test_restart_mid_alert(self):
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        again = self.make()
        await again.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await self.settle()
        await again.on_message(self.msg(2, END))
        self.assertEqual(self.bot.kinds, ["post", "edit", "text"])
        third = self.make()
        await third.on_message(self.msg(1, NEW.format(NO_SHARON), "no"))
        await third.on_message(self.msg(2, END))
        await self.settle()
        self.assertEqual(len(self.bot.calls), 3)

    async def test_old_backlog_ignored(self):
        await self.app.on_message(self.msg(1, NEW.format(NO_SHARON), "no", age=3600))
        await self.settle()
        self.assertEqual(self.bot.calls, [])

    async def test_earlier_all_clear_does_not_close_a_new_alert(self):
        await self.app.on_message(self.msg(5, NEW.format(NO_SHARON), "no"))
        await self.app.on_message(self.msg(4, END))
        await self.settle()
        self.assertEqual(self.bot.kinds, ["post"])

    async def test_unfamiliar_wording_reported_once(self):
        text = "הודעה מסוג חדש\nזוהו שיגורים לעבר דן"
        for i in (1, 2):
            await self.app.on_message(self.msg(i, text))
        self.assertEqual(len(self.owner), 1)


class StayingAlive(unittest.IsolatedAsyncioTestCase):
    async def test_poll_recovers_missed_messages_then_gives_up(self):
        seen = []

        class App:
            async def on_message(self, m): seen.append(m.id)

        class User:
            n = 0

            async def get_messages(self, ch, limit):
                self.n += 1
                if self.n == 1:
                    return [NS(id=2), NS(id=1)]
                raise ConnectionError

        with tempfile.TemporaryDirectory() as tmp:
            beat = bot.Heartbeat(Path(tmp, "heartbeat"))
            self.assertIsNone(beat.down_for())
            with self.assertRaises(RuntimeError):
                await bot.poll_forever(App(), User(), beat, seconds=0, max_failures=3)
            self.assertLess(beat.down_for(), 5)
        self.assertEqual(seen, [1, 2])


if __name__ == "__main__":
    unittest.main()
