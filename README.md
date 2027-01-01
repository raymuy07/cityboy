# CityBoy

Telegram bot that watches `@tzevaadomm` for Pikud HaOref pre-alert maps, predicts whether a siren will follow in central Tel Aviv, and posts the prediction to `@cityboy_alerts`.

**Never run two copies at once.** Two bots sharing one Telegram session will conflict. Only run this if Guy asks you to.

## How it decides

| Image model says | Sharon (`שרון`) in the region list | Post |
|---|---|---|
| Siren | Either | 🔴 with the model's number |
| No siren | No | 🟢 "probably a false alarm", with the model's number |
| No siren | Yes | 🔴 70% |
| Model, map or region list unreadable | Any | 🔴 70% |

The Sharon rule comes from 181 past alerts for the center. A siren followed 126 of the 150 that listed Sharon, including both alerts the model got badly wrong (7 April and 8 June 2026). Green can still be wrong.

Alerts that don't list the center (`דן`) are saved but not posted.

**Timing:** it posts once the map has been still for 10 seconds, and never waits more than 20. If the map changes later, it updates the post quietly. If the verdict flips, it sends a new post and then deletes the old one.

## Files

| File | What it does |
|---|---|
| `bot.py` | Live listener |
| `alerts.py` | Reads the channel's wording and regions, and holds the decision rules |
| `inference.py` | The image model |
| `notify.py` | Private messages to Guy |
| `cityboy.service` | Starts the bot on boot and after crashes (Linux) |
| `test_cityboy.py` | Tests with fake Telegram clients |
| `replay/` | Runs the March-June 2026 alerts through the real code |
| `logs/cityboy.log` | Log, kept to about 55 MB |
| `data/alerts/<message id>/` | Every version of each map, its text, the prediction and the outcome |

## Secret files

Get these from Guy and put them next to `bot.py`. Git ignores them. Don't share them.

- `cityboy_listener.session` and `cityboy_bot.session`
- `.env`, containing:

| Setting | Meaning |
|---|---|
| `TELEGRAM_API_ID`, `TELEGRAM_API_HASH` | From https://my.telegram.org |
| `TELEGRAM_BOT_TOKEN` | The posting bot |
| `TELEGRAM_CHANNEL` | Where predictions go |
| `TELEGRAM_NOTIFY_CHAT_ID` | Who gets private notices when something breaks |
| `HEALTHCHECK_URL` | Optional, see below |

## Before every change

```bash
python -m unittest
python replay/replay.py
```

The first replay downloads the maps, which takes a few minutes. It fails if any past siren would have been marked green.

## Run on badman54

The code lives in `~/cityboy`, with its Python environment in `~/cityboy/venv`.

```bash
cd ~/cityboy
venv/bin/python notify.py "test"     # you should get a private message
venv/bin/python bot.py --dry-run     # listens for real, posts nothing; Ctrl+C to stop

mkdir -p ~/.config/systemd/user
cp cityboy.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now cityboy
```

| What | Command |
|---|---|
| Is it running? | `systemctl --user status cityboy` |
| Follow the log | `tail -f ~/cityboy/logs/cityboy.log` |
| Stop / start | `systemctl --user stop cityboy` / `start` |

It starts on boot because lingering is on for the user (`loginctl enable-linger guy`).

## Run with Docker

```bash
docker build -t cityboy .
docker run -d --restart unless-stopped --name cityboy \
  -v cityboy-data:/app/data -v cityboy-logs:/app/logs cityboy
docker logs -f cityboy
```

The image contains the secret files, so never push it to a public registry.

## When it goes down

It restarts after a crash, a hang, or 5 minutes without reaching the channel. You get a private message when it crashes, and another with the length of the gap if it was away for more than 3 minutes.

A dead machine or lost internet can't send a message. To hear about those, create a check on a service such as healthchecks.io and put its ping address in `HEALTHCHECK_URL`. That service messages you when the pings stop.

## Logging in again

If the log says the user session is logged out, stop the bot and run this in its folder. Telegram sends a code to the account's app.

```bash
venv/bin/python -c "
import os
from dotenv import load_dotenv
from telethon.sync import TelegramClient
load_dotenv('.env')
TelegramClient('cityboy_listener', int(os.environ['TELEGRAM_API_ID']), os.environ['TELEGRAM_API_HASH']).start()"
```
