import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from lumen.memory import Memory, to_user, turn

NOW = datetime(2026, 12, 24, 15, 0)
KEY = "ab" * 32


@pytest.fixture
def mem(tmp_path):
    m = Memory(tmp_path / "memory.db", KEY)
    yield m
    m.close()


def say(deps, action, arg="", text="", now=NOW):
    async def go():
        return " ".join([s async for s in turn(action, arg, text or arg, deps, now)])

    return asyncio.run(go())


def answer(deps, text):
    async def go():
        ask, deps.pending = deps.pending, None
        out = ask(text)
        return None if out is None else " ".join([s async for s in out])

    return asyncio.run(go())


def deps_for(mem):
    return SimpleNamespace(memory=mem, pending=None)


def test_fact_is_read_back_and_saved_only_after_yes(mem):
    d = deps_for(mem)
    out = say(d, "remember", "my locker code is 4512")
    assert "your locker code is 4512" in out and out.endswith("?") and mem.facts() == []
    assert "won't" in answer(d, "No.") and mem.facts() == []
    say(d, "remember", "my locker code is 4512")
    assert "remember" in answer(d, "Yes please.").lower() and mem.facts() == ["my locker code is 4512"]


def test_something_else_instead_of_yes_saves_nothing(mem):
    d = deps_for(mem)
    say(d, "remember", "my locker code is 4512")
    assert answer(d, "What time is it?") is None and mem.facts() == []


def test_recall_repeats_the_exact_words_or_admits_not_knowing(mem):
    d = deps_for(mem)
    for f in ("my locker code is 4512", "Sara is allergic to peanuts", "I parked on level three"):
        mem.add_fact(f, NOW)
    assert "your locker code is 4512" in say(d, "recall", "locker code", "What's my locker code?")
    assert "peanuts" in say(d, "recall", "", "Do you remember what Sara is allergic to?")
    assert "you parked on level three" in say(d, "recall", "", "Do you remember where I parked?")
    assert "don't have a note" in say(d, "recall", "", "What's my shoe size?")


def test_forget_asks_first_then_deletes(mem):
    d = deps_for(mem)
    for f in ("my locker code is 4512", "Sara is allergic to peanuts"):
        mem.add_fact(f, NOW)
    assert "locker code" in say(d, "forget", "my locker code") and len(mem.facts()) == 2
    answer(d, "yes")
    assert mem.facts() == ["Sara is allergic to peanuts"]
    assert "peanuts" in say(d, "forget", "that")
    answer(d, "no")
    assert len(mem.facts()) == 1


def test_forget_everything_needs_the_full_phrase_and_leaves_no_trace(mem, tmp_path):
    d = deps_for(mem)
    mem.add_fact("my locker code is 4512", NOW)
    mem.add_reminder(NOW, "call Ali")
    say(d, "forget", "everything")
    answer(d, "yes")
    assert mem.facts()  # a plain yes is too easy to say by accident
    say(d, "forget", "everything")
    answer(d, "Yes, forget everything.")
    assert mem.facts() == [] and mem.reminders() == []


def test_reminders_are_confirmed_listed_and_fired_once(mem):
    d = deps_for(mem)
    out = say(d, "remind", text="Remind me to call my mother at 5 pm.")
    assert "today at 5 PM" in out and "call your mother" in out
    assert "call your mother" in say(d, "list_reminders")
    assert mem.due(NOW) == []
    [(rid, _, what)] = mem.due(NOW + timedelta(hours=3))
    assert what == "call my mother"
    mem.done(rid)
    assert mem.due(NOW + timedelta(hours=3)) == [] and "no reminders" in say(d, "list_reminders")


def test_reminder_without_a_time_asks_for_one(mem):
    d = deps_for(mem)
    assert "When" in say(d, "remind", text="Remind me to call Ali.")
    assert "today at 6 PM" in answer(d, "At six.")
    assert len(mem.reminders()) == 1


def test_database_is_encrypted_and_needs_its_key(tmp_path):
    path = tmp_path / "memory.db"
    m = Memory(path, KEY)
    m.add_fact("my locker code is 4512", NOW)
    m.close()
    for f in tmp_path.iterdir():
        assert b"locker" not in f.read_bytes() and b"4512" not in f.read_bytes()
    with pytest.raises(Exception, match="not a database"):
        Memory(path, "cd" * 32)
    again = Memory(path, KEY)
    assert again.facts() == ["my locker code is 4512"]
    again.close()


@pytest.mark.parametrize("odd", ['"', "a* OR b", "NEAR(", "'; DROP TABLE facts;--", "", "the of is"])
def test_search_survives_odd_input(mem, odd):
    mem.add_fact("my locker code is 4512", NOW)
    mem.search(odd)
    assert mem.facts()


def test_to_user():
    assert to_user("my keys are in my bag") == "your keys are in your bag"
    assert to_user("I was late and I'm sorry") == "you were late and you're sorry"


@pytest.mark.parametrize("reply", ["No, don't forget everything.", "Do not forget everything!", "I didn\u2019t say forget everything.",
                                   "What does forget everything do?", "Yes, never forget everything.", "Forget everything about Mars."])
def test_wipe_ignores_anything_but_the_exact_confirmation(mem, reply):
    d = deps_for(mem)
    mem.add_fact("my locker code is 4512", NOW)
    say(d, "forget", "everything")
    answer(d, reply)
    assert mem.facts() == ["my locker code is 4512"]


@pytest.mark.parametrize("reply,saved", [("Yes.", 1), ("Yeah, that's right.", 1), ("Okay, save it please.", 1),
                                         ("Yes, but the code is 4513.", 0), ("Right, what time is it?", 0), ("No.", 0)])
def test_only_a_plain_yes_saves(mem, reply, saved):
    d = deps_for(mem)
    say(d, "remember", "my locker code is 4512")
    answer(d, reply)
    assert len(mem.facts()) == saved


def test_forgetting_also_clears_the_conversation(mem):
    d = deps_for(mem)
    cleared = []
    d.brain = SimpleNamespace(clear_history=lambda: cleared.append(1))
    mem.add_fact("my locker code is 4512", NOW)
    say(d, "forget", "locker code")
    answer(d, "yes")
    assert cleared


def test_paired_devices_are_stored_and_removed(mem):
    mem.add_device("ab" * 32)
    assert mem.devices() == ["ab" * 32]
    mem.forget_devices()
    assert mem.devices() == []
