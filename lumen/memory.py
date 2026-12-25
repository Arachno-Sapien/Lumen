"""Facts and reminders in an encrypted SQLite file, and the spoken conversation around them."""

from datetime import datetime
from pathlib import Path
import re
import secrets
from typing import AsyncIterator

import numpy as np

from lumen.when import parse_length, parse_when, say_length, say_when

# The whole reply has to be a yes: "yes, but the code is 4513" isn't one.
_YES = re.compile(
    r"^\W*(?:(?:yes|yeah|yep|yup|sure|correct|right|ok|okay|please|do|save|remember|forget|delete|it|that|thanks|thank\s+you|"
    r"that's\s+(?:right|correct))\b\W*)+$",
    re.I,
)
_YES_WIPE = re.compile(r"^\W*yes\W+(?:please\W+)?forget\s+everything\W*(?:please\W*)?$", re.I)
_ALL = re.compile(r"^\W*(?:yes\W+)?(?:please\W+)?(?:(?:cancel|delete|remove)\s+)?(?:all|both|everything|every\s+one)(?:\s+of\s+(?:them|it))?\W*(?:please\W*)?$", re.I)
_NO = re.compile(r"\b(?:no|nope|nah|not|never|cancel|wrong|stop|keep|don't|didn't|do\s+not)\b", re.I)
_COMMON = set(
    "a an the is are was were am be been do does did can could would will you your i my me mine we our it its this that "
    "of to in on at for with and or not what whats when whens where wheres who whos why how which remember still tell "
    "know about have has had please".split()
)


def to_user(text: str) -> str:
    """Turn the user's own words around: "my keys" becomes "your keys"."""
    for a, b in ((r"I\s+was", "you were"), (r"I\s+am|I'm", "you're"), (r"I", "you"), (r"me", "you"),
                 (r"my", "your"), (r"mine", "yours"), (r"myself", "yourself")):
        text = re.sub(rf"\b(?:{a})\b", b, text, flags=re.I)
    return text


def sentence(text: str) -> str:
    """Capital first letter, leaving "PM" and names alone."""
    return text[:1].upper() + text[1:]


def stored_key() -> str:
    """Return the database key from Windows Credential Manager, creating it the first time."""
    import keyring

    key = keyring.get_password("lumen", "memory")
    if key is None:
        key = secrets.token_hex(32)
        keyring.set_password("lumen", "memory", key)
    return key


class Memory:
    def __init__(self, path: Path, key: str) -> None:
        from sqlcipher3 import dbapi2

        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("the memory key must be 64 hex digits")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = dbapi2.connect(str(path), isolation_level=None)
        self._db.execute(f"PRAGMA key = \"x'{key}'\"")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA secure_delete = ON")
        self._db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS facts USING fts5(text, created UNINDEXED, tokenize='porter unicode61')")
        self._db.execute("CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY, due TEXT NOT NULL, text TEXT NOT NULL)")
        self._db.execute("CREATE TABLE IF NOT EXISTS objects (id INTEGER PRIMARY KEY, name TEXT NOT NULL, vector BLOB NOT NULL)")
        self._db.execute("CREATE TABLE IF NOT EXISTS devices (id INTEGER PRIMARY KEY, key_hash TEXT NOT NULL, created TEXT NOT NULL)")

    def close(self) -> None:
        self._db.close()

    def add_fact(self, text: str, now: datetime) -> None:
        self._db.execute("INSERT INTO facts VALUES (?, ?)", (text, now.isoformat()))

    def facts(self) -> list[str]:
        return [t for (t,) in self._db.execute("SELECT text FROM facts ORDER BY rowid")]

    def notes(self) -> list[tuple[int, str, str]]:
        """Every fact with its id and when it was saved, newest first."""
        return self._db.execute("SELECT rowid, text, created FROM facts ORDER BY rowid DESC").fetchall()

    def last(self) -> tuple[int, str] | None:
        return self._db.execute("SELECT rowid, text FROM facts ORDER BY rowid DESC LIMIT 1").fetchone()

    def search(self, query: str, limit: int = 3) -> list[tuple[int, str]]:
        """Best matching facts first. Common words are ignored, so an unrelated question finds nothing."""
        words = [w for w in re.findall(r"\w+", query.lower().replace("'", "")) if w not in _COMMON]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        return self._db.execute(
            "SELECT rowid, text FROM facts WHERE facts MATCH ? ORDER BY bm25(facts) LIMIT ?", (match, limit)
        ).fetchall()

    def forget(self, rowid: int) -> None:
        self._db.execute("DELETE FROM facts WHERE rowid = ?", (rowid,))

    def wipe(self) -> None:
        self._db.execute("DELETE FROM facts")
        self._db.execute("DELETE FROM reminders")
        self._db.execute("DELETE FROM objects")
        self._db.execute("VACUUM")
        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def add_reminder(self, due: datetime, text: str) -> None:
        self._db.execute("INSERT INTO reminders (due, text) VALUES (?, ?)", (due.isoformat(), text))

    def reminders(self) -> list[tuple[int, datetime, str]]:
        rows = self._db.execute("SELECT id, due, text FROM reminders ORDER BY due").fetchall()
        return [(i, datetime.fromisoformat(d), t) for i, d, t in rows]

    def due(self, now: datetime) -> list[tuple[int, datetime, str]]:
        return [r for r in self.reminders() if r[1] <= now]

    def done(self, rid: int) -> None:
        self._db.execute("DELETE FROM reminders WHERE id = ?", (rid,))

    def add_device(self, key_hash: str) -> None:
        self._db.execute("INSERT INTO devices (key_hash, created) VALUES (?, ?)", (key_hash, datetime.now().isoformat()))

    def devices(self) -> list[str]:
        return [h for (h,) in self._db.execute("SELECT key_hash FROM devices")]

    def pairing_era(self) -> int:
        """Changes when all phones are unpaired, so a running Lumen can drop an unused pairing code."""
        return self._db.execute("PRAGMA user_version").fetchone()[0]

    def forget_devices(self) -> None:
        self._db.execute("DELETE FROM devices")
        self._db.execute(f"PRAGMA user_version = {self.pairing_era() + 1}")

    # Taught objects are stored as DINOv2 vectors. The name "" holds the background they must beat.

    def save_object(self, name: str, vectors: np.ndarray, background: np.ndarray, keep: int = 200) -> None:
        rows = [(name.lower(), v.astype(np.float16).tobytes()) for v in vectors] + [("", v.astype(np.float16).tobytes()) for v in background]
        self._db.execute("DELETE FROM objects WHERE name = ?", (name.lower(),))
        self._db.executemany("INSERT INTO objects (name, vector) VALUES (?, ?)", rows)
        self._db.execute("DELETE FROM objects WHERE name = '' AND id NOT IN "
                         "(SELECT id FROM objects WHERE name = '' ORDER BY id DESC LIMIT ?)", (keep,))

    def object_vectors(self, name: str) -> np.ndarray:
        rows = self._db.execute("SELECT vector FROM objects WHERE name = ?", (name.lower(),)).fetchall()
        return np.array([np.frombuffer(b, np.float16) for (b,) in rows], np.float32).reshape(-1, 384)

    def objects(self) -> list[str]:
        return [n for (n,) in self._db.execute("SELECT DISTINCT name FROM objects WHERE name != '' ORDER BY name")]

    def taught(self, name: str) -> str | None:
        """Return the stored name for what the user said, ignoring "my" and a plural s."""
        said = re.sub(r"^(?:my|the)\s+", "", name.lower().strip(" .?!"))
        for n in self.objects():
            if n.removesuffix("s") == said.removesuffix("s"):
                return n
        return None

    def forget_object(self, name: str) -> None:
        self._db.execute("DELETE FROM objects WHERE name = ?", (name.lower(),))


_TIMER = re.compile(r"^\d+ (?:hour|minute|second)\b.*\btimer\b", re.I)


def kind(text: str) -> str:
    """Timers and alarms are kept as reminders with a fixed wording."""
    return "alarm" if text == "alarm" else "timer" if _TIMER.match(text) else "reminder"


def announce(text: str, now: datetime) -> list[str]:
    """What to say when it's time. A timer or an alarm is said twice, because nobody may be paying attention."""
    if kind(text) == "timer":
        return [f"Your {text} is done."] * 2
    if kind(text) == "alarm":
        return [f"This is your alarm. It's {say_when(now, now).removeprefix('today at ')}."] * 2
    return [f"Reminder: {to_user(text)}."]


async def _say(*sentences: str) -> AsyncIterator[str]:
    for s in sentences:
        yield s


def clear_history(deps) -> None:
    """A forgotten note may have been quoted in the conversation so far, or in the last reply, so drop those too."""
    deps.last_reply = []
    clear = getattr(getattr(deps, "brain", None), "clear_history", None)
    if clear:
        clear()


def _confirm(deps, on_yes, no: str, yes_rx: re.Pattern = _YES) -> None:
    """Ask the next utterance for a yes. deps.pending returns None if the user said something else."""

    def reply(text: str):
        text = text.replace("\u2019", "'")
        if _NO.search(text):  # first, because "no, don't forget everything" contains the magic words
            return _say(no)
        if yes_rx.search(text):
            return _say(on_yes())
        return _say(no) if _YES.search(text) else None

    deps.pending = reply


async def turn(action: str, arg: str, text: str, deps, now: datetime) -> AsyncIterator[str]:
    """Handle one memory request, yielding sentences to speak."""
    mem: Memory = deps.memory

    if action == "remember":
        fact = arg.strip()

        def save() -> str:
            mem.add_fact(fact, now)
            return "I'll remember that."

        # Read back first: 3 of 7 spoken facts had a misheard word (docs/09, Finding 4).
        _confirm(deps, save, "Okay, I won't save it.")
        yield f"I heard: {to_user(fact).rstrip(' .')}."
        yield "Shall I remember that?"

    elif action == "recall":
        found = mem.search(text, limit=1)
        yield f"You told me: {to_user(found[0][1])}." if found else "I don't have a note about that."

    elif action == "list_facts":
        facts = mem.facts()
        if not facts:
            yield "I don't have any notes yet."
            return
        yield f"I have {len(facts)} note{'s' if len(facts) > 1 else ''}."
        for f in facts[-5:]:
            yield f"{sentence(to_user(f)).rstrip('.')}."

    elif action == "forget":
        target = arg.strip().lower()
        if target == "everything":

            def wipe() -> str:
                mem.wipe()
                clear_history(deps)
                return "Done. I've forgotten all your notes, reminders and objects."

            _confirm(deps, wipe, "Okay, I'll keep everything.", _YES_WIPE)
            yield "This deletes all your notes, reminders and taught objects for good."
            yield "To go ahead, say: yes, forget everything."
            return
        known = mem.taught(target)
        if known:

            def unlearn() -> str:
                mem.forget_object(known)
                return f"I've forgotten what your {known} looks like."

            _confirm(deps, unlearn, "Okay, I'll keep it.")
            yield f"Shall I forget what your {known} looks like?"
            return
        found = mem.last() if target in ("that", "it", "this", "the last one") else next(iter(mem.search(arg, 1)), None)
        if found is None:
            yield "I don't have a note about that."
            return

        def forget() -> str:
            mem.forget(found[0])
            clear_history(deps)
            return "Forgotten."

        _confirm(deps, forget, "Okay, I'll keep it.")
        yield f"The note is: {to_user(found[1])}."
        yield "Shall I forget it?"

    elif action == "timer":

        def start(said: str):
            length = parse_length(said)
            if length is None:
                return None
            label = re.search(r"\btimer\s+(?:called|named|to|for(?=\s+(?:the|my)\b))\s+(.+?)(?:\s+(?:for|of|in)\s+(?:\d|an?\b|half).*)?\W*$", text, re.I)
            name = re.sub(r"(hour|minute|second)s\b", r"\1", say_length(length)) + " timer" + (f" for {label[1]}" if label else "")
            mem.add_reminder((now if said is text else datetime.now()) + length, name)
            return f"Okay, {say_length(length)}, starting now."

        started = start(text)
        if started is None:
            deps.pending = lambda reply: _say(done) if (done := start(reply)) else None
            yield "For how long?"
        else:
            yield started

    elif action == "alarm":
        early = "wake" in text.lower() and not re.search(r"\b(?:[ap]\.?\s?m|noon|midday|afternoon|evening|tonight|night|in\s+\w+\s+(?:minute|hour)s?)\b", text, re.I)

        def ring(said: str):
            due, _ = parse_when(said + (" in the morning" if early else ""), now)
            if due is None or due <= now:
                return None
            mem.add_reminder(due, "alarm")
            return [f"Okay, your alarm is set for {say_when(due, now)}.", "Keep me open until then, or I can't ring."]

        rung = ring(text)
        if rung is None:
            deps.pending = lambda reply: _say(*done) if (done := ring(reply if re.match(r"\W*(?:in|at|for)\b", reply, re.I) else f"at {reply}")) else None
            yield "What time should I set it for?"
        for s in rung or []:
            yield s

    elif action == "time_left":
        running = [(due, t) for _, due, t in mem.reminders() if kind(t) == "timer" and due > now]
        if not running:
            yield "There's no timer running."
        for due, t in running[:5]:
            yield f"{sentence(say_length(due - now))} left on your {t}."

    elif action == "cancel":
        which = re.search(r"\b(timer|alarm|reminder)(s?)\b", text, re.I)
        what = which[1].lower()
        found = [r for r in mem.reminders() if kind(r[2]) == what]
        words = set(re.findall(r"\w+", text[which.end() :].lower())) - _COMMON
        named = [r for r in found if words & set(re.findall(r"\w+", r[2].lower()))]
        if words and named:
            found = named

        def drop(rows) -> str:
            for rid, _, _ in rows:
                mem.done(rid)
            return f"Okay, I've cancelled your {to_user(rows[0][2]) if what != 'reminder' else 'reminder to ' + to_user(rows[0][2])}." if len(rows) == 1 else f"Okay, I've cancelled all {len(rows)}."

        if not found:
            yield f"You have no {what}s."
        elif len(found) == 1 and not (words and not named):
            yield drop(found)
        elif words and not named:
            yield f"I don't have a {what} like that."
        else:

            def choose(reply: str):
                reply = reply.replace("\u2019", "'")
                heard = set(re.findall(r"\w+", reply.lower()))
                # "Cancel" is a no elsewhere, but here it's what was asked for. Any other no wins: "don't cancel all of them".
                if _NO.search(re.sub(r"\bcancel\b", "", reply, flags=re.I)) or heard & {"none", "nothing", "neither"}:
                    return _say("Okay, I'll keep them.")
                if _ALL.match(reply):
                    return _say(drop(found))
                one = [r for r in found if (heard - _COMMON) & set(re.findall(r"\w+", r[2].lower()))]
                return _say(drop(one[:1])) if one else None

            deps.pending = choose
            yield f"You have {len(found)}: {', '.join(to_user(r[2]) for r in found[:5])}."
            yield "Which one should I cancel, or all of them?"

    elif action == "read_list":
        name = arg or "list"
        start = f"on my {name}: "
        items = [t[len(start) :] for t in mem.facts() if t.lower().startswith(start)]
        yield f"On your {name}: {', '.join(items)}." if items else f"There's nothing on your {name}."

    elif action == "remind":
        due, what = parse_when(text, now)
        if not what:
            yield "What should I remind you about? Please say the whole reminder."
        elif due is not None and due <= now:
            yield "That time has already passed."
        elif due is None:

            def with_time(reply: str):
                when, _ = parse_when(reply if re.match(r"\W*(?:in|at|on|for|to|half|quarter)\b", reply, re.I) else f"at {reply}", now)
                return None if when is None else _say(_set(mem, when, what, now))

            deps.pending = with_time
            yield "When should I remind you?"
        else:
            yield _set(mem, due, what, now)

    elif action == "list_reminders":
        items = mem.reminders()
        if not items:
            yield "You have no reminders."
        for _, due, what in items[:5]:
            yield f"{sentence(say_when(due, now))}: {to_user(what)}."


def _set(mem: Memory, due: datetime, what: str, now: datetime) -> str:
    mem.add_reminder(due, what)
    return f"Okay, {say_when(due, now)} I'll remind you to {to_user(what)}."
