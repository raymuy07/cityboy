"""
Reading the source channel's messages and deciding what to tell people.

Pure functions only (no Telegram, no model), so the rules are easy to test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TARGET_LOCATION = "תל אביב - מרכז העיר"
CENTER = "דן"
SHARON = "שרון"

# The channel renames its headlines now and then. In May 2026 it dropped the
# "מבזק פיקוד העורף - " and "עדכון פיקוד העורף - " prefixes, so match only the
# part that carries the meaning.
PREALERT_HEADLINE = "התרעה מקדימה"
PREALERT_BODY = "צפויות להתקבל התרעות"
EVENT_END_HEADLINE = "סיום אירוע"
SHORT_RANGE = ("קצרה", "לבנון")  # short-range Lebanon warnings: a different product

SHARON_PROBABILITY = 70.0


def normalize(text: str | None) -> str:
    """Drop invisible direction marks and unify the different dashes."""
    text = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text or "")
    text = re.sub(r"[\u2010-\u2015\u05be]", "-", text)
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def headline(text: str) -> str:
    """The title: everything before the date, or the first line."""
    return re.split(r"[\n(]", normalize(text), maxsplit=1)[0].strip()


# ---------------------------------------------------------------------------
# What kind of message is this?
# ---------------------------------------------------------------------------

def is_event_end(text: str) -> bool:
    return EVENT_END_HEADLINE in headline(text)


def is_prealert(text: str) -> bool:
    """Either the headline or the body is enough, so one renaming can't silence us."""
    if is_event_end(text):
        return False
    title = headline(text)
    if any(word in title for word in SHORT_RANGE):
        return False
    return PREALERT_HEADLINE in title or PREALERT_BODY in normalize(text)


def wording_changed(text: str) -> bool:
    """A pre-alert that matches only one of the two phrases: worth a human look."""
    if not is_prealert(text):
        return False
    return not (PREALERT_HEADLINE in headline(text) and PREALERT_BODY in normalize(text))


def is_target_siren(text: str) -> bool:
    """Central Tel Aviv appears in a siren list.

    Long lists continue in follow-up messages with no headline of their own, so
    this accepts any message naming the target that isn't another known kind.
    """
    if is_prealert(text) or is_event_end(text):
        return False
    title = headline(text)
    if "מבזק" in title or "עדכון" in title:
        return False
    return TARGET_LOCATION in normalize(text)


def looks_unfamiliar(text: str) -> bool:
    """Mentions launches and the center, yet fits nothing we know."""
    clean = normalize(text)
    if is_prealert(text) or is_event_end(text) or is_target_siren(text):
        return False
    if any(word in headline(text) for word in SHORT_RANGE):
        return False
    return "שיגורים" in clean and mentions_center(text)


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------

def mentions_center(text: str) -> bool:
    clean = normalize(text)
    return bool(re.search(rf"\b{CENTER}\b", clean)) or "תל אביב" in clean


def parse_regions(text: str) -> list[str] | None:
    """Regions in the order the channel added them, or None if unreadable."""
    match = re.search(
        r"(?:באזורים|באזור)\s+(.+?)(?=\s*(?:\n|לרשימת|צופר|$))", normalize(text)
    )
    if not match:
        return None
    regions = [r.strip(" .:") for r in match[1].split(",")]
    return [r for r in regions if r] or None


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    probability: float  # 0-100, the number people see
    siren_likely: bool
    reason: str


def decide(model: dict | None, regions: list[str] | None) -> Decision:
    """Combine the image model with the Sharon rule.

    "Probably a false alarm" needs two things: the model says no, and Sharon is
    not in the region list. In 181 past alerts for the center, a siren followed
    126 of the 150 that listed Sharon, including both the model got badly wrong.
    Anything we could not read counts as danger.
    """
    if model is None:
        return Decision(SHARON_PROBABILITY, True, "no-model")
    if model["is_tel_aviv"]:
        return Decision(model["probability"], True, model["layer"])
    if regions is None:
        return Decision(SHARON_PROBABILITY, True, "regions-unreadable")
    if any(r in (SHARON, "ה" + SHARON) for r in regions):
        return Decision(SHARON_PROBABILITY, True, "sharon-rule")
    return Decision(model["probability"], False, model["layer"])
