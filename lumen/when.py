"""Turn spoken times ("tomorrow at nine", "in ten minutes") into datetimes and back."""

from datetime import datetime, timedelta
import re

_WORDS = "one two three four five six seven eight nine ten eleven twelve".split()
_NUMBER = {w: i for i, w in enumerate(_WORDS, 1)} | {"a": 1, "an": 1, "fifteen": 15, "twenty": 20, "thirty": 30,
                                                      "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90}
_DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_N = r"(\d+|" + "|".join(sorted(_NUMBER, key=len, reverse=True)) + r")"
_AMPM = r"(?:\s*([ap])\.?\s?m\b\.?)"

_HALF_HOUR = re.compile(r"\bin\s+half\s+an\s+hour\b", re.I)
_IN = re.compile(rf"(?:\bin|^\s*for)\s+{_N}\s+(second|minute|hour|day|week)s?(\s+and\s+a\s+half)?\b", re.I)
_DAY = re.compile(rf"\b(?:for\s+|on\s+|next\s+|this\s+)*(today|tonight|tomorrow|{'|'.join(_DAYS)})\b", re.I)
_PART = re.compile(r"\b(?:in\s+the\s+)?(morning|afternoon|evening)\b|\bat\s+(night)\b", re.I)
_PAST = re.compile(rf"\b(?:at\s+)?(half|quarter)\s+(past|to)\s+{_N}{_AMPM}?", re.I)
_CLOCK = re.compile(rf"\b(?:at|for|by)\s+{_N}\b(?!\s+(?:second|minute|hour|day|week))(?:[:.](\d\d)|\s+(fifteen|twenty|thirty|forty|forty-five|fifty))?(?:\s+o'?clock)?{_AMPM}?"
                    rf"|\b(\d{{1,2}})(?:[:.](\d\d))?{_AMPM}", re.I)
_NAMED = re.compile(r"\b(?:at\s+)?(noon|midday|midnight)\b", re.I)
_LEAD = re.compile(r"^\W*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:remind\s+me|(?:set|make|add|create)\s+(?:a|me\s+a)\s+reminder|(?:\w+\s+)?a\s+reminder)\b", re.I)


_LENGTH = re.compile(rf"\b{_N}[\s-]+(second|minute|hour)s?\b(\s+and\s+a\s+half\b)?", re.I)


def parse_length(text: str) -> timedelta | None:
    """Add up a length of time: "60 seconds", "an hour and ten minutes", "half an hour"."""
    text, total = re.subn(r"\bhalf\s+an?\s+hour\b", "30 minutes", text, flags=re.I)[0], timedelta()
    text = re.sub(r"\bhalf\s+a\s+minute\b", "30 seconds", text, flags=re.I)
    for n, unit, half in _LENGTH.findall(text):
        one = timedelta(**{unit.lower() + "s": 1})
        total += one * _num(n) + (one / 2 if half else timedelta())
    return total or None


def say_length(length: timedelta) -> str:
    """"1 hour 10 minutes", leaving out what is zero. Seconds are left out of anything over an hour."""
    s = max(1, round(length.total_seconds()))
    parts = [(s // 3600, "hour"), (s % 3600 // 60, "minute"), (s % 60 if s < 3600 else 0, "second")]
    return " ".join(f"{n} {unit}{'s' if n > 1 else ''}" for n, unit in parts if n)


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _NUMBER[s.lower()]


def parse_when(text: str, now: datetime) -> tuple[datetime | None, str]:
    """Return (due time or None, what to be reminded of)."""
    text = _LEAD.sub("", text)
    found: dict[str, re.Match] = {}

    def take(name: str, rx: re.Pattern) -> re.Match | None:
        nonlocal text
        m = rx.search(text)
        if m:
            found[name] = m
            text = text[: m.start()] + " " + text[m.end() :]
        return m

    due = None
    if take("half", _HALF_HOUR):
        due = now + timedelta(minutes=30)
    elif m := take("in", _IN):
        unit = timedelta(**{m[2].lower() + "s": 1})
        due = now + unit * _num(m[1]) + (unit / 2 if m[3] else timedelta())
    else:
        day, part = take("day", _DAY), take("part", _PART)
        hour = minute = None
        half = ""
        if m := take("named", _NAMED):
            hour, minute, half = (0, 0, "a") if m[1].lower() == "midnight" else (12, 0, "p")
        elif m := take("past", _PAST):
            minutes = 30 if m[1].lower() == "half" else 15
            hour, minute, half = _num(m[3]), minutes, (m[4] or "").lower()
            if m[2].lower() == "to":
                hour, minute = hour - 1, 60 - minutes
        elif m := take("clock", _CLOCK):
            n, mm, word, ap = (m[1], m[2], m[3], m[4]) if m[1] else (m[5], m[6], None, m[7])
            hour, minute, half = _num(n), int(mm) if mm else _NUMBER[word.lower()] if word else 0, (ap or "").lower()
        if day or part or hour is not None:
            due = _resolve(now, day and day[1].lower(), part and (part[1] or part[2]).lower(), hour, minute or 0, half)

    what = re.sub(r"\s+", " ", text).strip(" .,!?")
    what = re.sub(r"^(?:to|that|about|for)\s+", "", what, flags=re.I)
    return due, what


def _resolve(now, day, part, hour, minute, half):
    date = now.date()
    if day == "tomorrow":
        date += timedelta(days=1)
    elif day in _DAYS:
        date += timedelta(days=(_DAYS.index(day) - now.weekday()) % 7 or 7)
    if day == "tonight":
        part = "night"
    guessed = False
    if hour is None:
        hour = {"morning": 9, "afternoon": 15, "evening": 19, "night": 20}.get(part, 9)
    elif half:
        hour = hour % 12 + (12 if half == "p" else 0)
    elif part in ("afternoon", "evening", "night") and hour < 12:
        hour += 12
    elif hour <= 12 and not part:
        guessed = True
    due = datetime.combine(date, datetime.min.time()).replace(hour=hour % 24, minute=minute)
    if guessed and day in (None, "today"):  # "at 5" means the next 5 o'clock
        while due <= now:
            due += timedelta(hours=12)
    elif guessed and hour < 7:  # "tomorrow at 5" is more likely the afternoon
        due += timedelta(hours=12)
    elif due <= now and day is None:
        due += timedelta(days=1)
    return due


def say_when(due: datetime, now: datetime) -> str:
    clock = f"{due.hour % 12 or 12}{f':{due.minute:02d}' if due.minute else ''} {'AM' if due.hour < 12 else 'PM'}"
    days = (due.date() - now.date()).days
    day = "today" if days == 0 else "tomorrow" if days == 1 else (
        f"on {due:%A}" if 1 < days < 7 else f"on {due:%B} {due.day}")
    return f"{day} at {clock}"
