import asyncio
import csv
import json
from pathlib import Path

import httpx
import pytest

from lumen.router import CANNOT, Route, route, rule_route

HELDOUT = Path(__file__).parent / "data" / "router_heldout.tsv"


def _rows(path: Path):
    return list(csv.reader(path.open(encoding="utf-8"), delimiter="\t"))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Where did I leave my keys?", Route("find_object", "keys")),
        ("Can you find my glasses?", Route("find_object", "glasses")),
        ("Read the label on this bottle for me.", Route("read_text", "")),
        ("What does this letter say?", Route("read_text", "")),
        ("Remember that my locker code is 4512.", Route("remember", "my locker code is 4512")),
        ("Don't forget that Ali owes me 2000 rupees.", Route("remember", "Ali owes me 2000 rupees")),
        ("Stop.", Route("stop", "")),
        ("What time is it?", Route("time", "")),
        ("Do you still remember my shoe size?", Route("recall", "Do you still remember my shoe size?")),
        ("What's my locker code?", Route("recall", "What's my locker code?")),
        ("Remember when we went to Paris?", Route("chat", "Remember when we went to Paris?")),
        ("What do you remember?", Route("list_facts", "")),
        ("This is my insulin pen.", Route("teach", "insulin pen")),
        ("Learn what my wallet looks like.", Route("teach", "wallet")),
        ("Guide me to the chair.", Route("guide", "chair")),
        ("Keep looking for my keys.", Route("guide", "keys")),
        ("Forget about my locker code.", Route("forget", "my locker code")),
        ("Forget everything.", Route("forget", "everything")),
        ("Remind me to call Ali at five.", Route("remind", "Remind me to call Ali at five.")),
        ("Do I have any reminders?", Route("list_reminders", "")),
        ("Where is my phone?", Route("find_object", "phone")),
        ("Can you tell me where my reading glasses are?", Route("find_object", "reading glasses")),
        ("Is it safe to walk here?", Route("look", "Is it safe to walk here?")),
        ("Turn off the camera.", Route("stop_looking", "")),
        ("What day is it to-day?", Route("date", "")),
        ("Do you know what time it is right now?", Route("time", "")),
        ("What colour is this shirt?", Route("look", "What colour is this shirt?")),
        ("Tell me a short joke about cats.", None),
        ("What are you looking at?", Route("look", "What are you looking at?")),
        ("What do you see right now?", Route("look", "What do you see right now?")),
        ("What do you see in Hamlet's character?", None),
        ("What can you do?", Route("help", "")),
        ("How do I use this?", Route("help", "")),
        ("What are your capabilities?", Route("help", "")),
        ("Of capabilities.", Route("help", "")),  # the start is sometimes lost after "hey Jarvis"
        ("The time.", Route("time", "")),
        ("The time machine is a novel.", None),
        ("Be a reminder for two minutes.", Route("remind", "Be a reminder for two minutes.")),
        ("Remember that I set a reminder yesterday.", Route("remember", "I set a reminder yesterday")),
        ("What can you do with leftover rice?", None),
        ("Help me!", Route("cannot", CANNOT["emergency"])),
        ("Help me find my keys.", Route("find_object", "keys")),
        ("Call an ambulance!", Route("cannot", CANNOT["emergency"])),
        ("I've fallen and I can't get up.", Route("cannot", CANNOT["emergency"])),
        ("What is a heart attack?", None),
        ("Where is the nearest hospital?", Route("cannot", CANNOT["places"])),
        ("Keep a timer of 60 seconds.", Route("timer", "Keep a timer of 60 seconds.")),
        ("Ten minute timer.", Route("timer", "Ten minute timer.")),
        ("How does a timer work?", None),
        ("Remind me to buy a timer at five.", Route("remind", "Remind me to buy a timer at five.")),
        ("How much time is left?", Route("time_left", "")),
        ("Wake me up at six thirty.", Route("alarm", "Wake me up at six thirty.")),
        ("Stop the alarm.", Route("cancel", "Stop the alarm.")),
        ("Repeat that please.", Route("repeat", "")),
        ("Speak a bit louder.", Route("louder", "")),
        ("Turn the volume down.", Route("quieter", "")),
        ("Can you speak more slowly?", Route("slower", "")),
        ("How much battery do I have?", Route("battery", "")),
        ("What is a battery made of?", None),
        ("Add milk to my shopping list.", Route("remember", "on my shopping list: milk")),
        ("What's on my shopping list?", Route("read_list", "shopping list")),
        ("Take a note: buy milk.", Route("remember", "buy milk")),
        ("Delete my last note.", Route("forget", "that")),
        ("Play some music.", Route("cannot", CANNOT["play"])),
        ("Play a game with me.", None),
        ("Call my mother.", Route("cannot", CANNOT["call"])),
        ("What do you call a baby goat?", None),
        ("Open YouTube.", Route("cannot", CANNOT["open"])),
        ("What's the weather today?", Route("cannot", CANNOT["online"])),
        ("Turn on the lights.", Route("cannot", CANNOT["switch"])),
        ("Turn the page and read it.", None),
    ],
)
def test_rule_route(text, expected):
    assert rule_route(text) == expected


def test_llm_route_falls_back_to_chat_on_error():
    def boom(request):
        raise httpx.ConnectError("down")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as c:
            return await route("How many days are in a leap year?", c, "m")

    assert asyncio.run(go()) == Route("chat", "How many days are in a leap year?")


def test_rules_never_wrong_on_heldout():
    """Rules may pass on a sentence (None), but when they decide, they must be right."""
    wrong = [
        (t, a, rule_route(t).action)
        for t, a, _ in _rows(HELDOUT)
        if rule_route(t) is not None and rule_route(t).action != a
        and not (a == "chat" and rule_route(t).action == "cannot")  # the labels are older than "I can't do that"
    ]
    assert wrong == []


@pytest.mark.slow
@pytest.mark.parametrize("name", ["router_cases.tsv", "router_heldout.tsv"])
def test_router_accuracy(name):
    rows = _rows(Path(__file__).parent / "data" / name)
    answered = []

    async def count(resp):
        answered.append(resp.status_code == 200)

    async def go():
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:11434", timeout=60, event_hooks={"response": [count]}
        ) as c:
            return [await route(t, c, "qwen3-vl:2b-instruct-q4_K_M") for t, _, _ in rows]

    got = asyncio.run(go())
    # llm_route falls back to chat when Ollama is down; that must not pass as a score.
    llm_calls = sum(rule_route(t) is None for t, _, _ in rows)
    assert answered.count(True) == llm_calls, "Ollama did not answer every fallback call"
    acc = sum(("chat" if g.action == "cannot" else g.action) == a for g, (_, a, _) in zip(got, rows)) / len(rows)
    print(f"{name}: {acc:.2%} on {len(rows)}")
    assert acc >= 0.90


def test_routing_keeps_the_model_loaded():
    sent = []

    async def go():
        def answer(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"message": {"content": '{"action": "chat", "arg": ""}'}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as c:
            await route("Why do birds sing?", c, "m")
            await route("Why do birds sing?", c, "m", "10m")

    asyncio.run(go())
    assert [b["keep_alive"] for b in sent] == [-1, "10m"]


def test_the_model_cannot_turn_an_instruction_into_a_note():
    async def go(text):
        answer = {"message": {"content": '{"action": "remember", "arg": "x"}'}}
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=answer))) as c:
            return (await route(text, c, "m")).action

    assert asyncio.run(go("Feed the cat for me.")) == "chat"
    assert asyncio.run(go("Would you store that my shoe size is nine?")) == "remember"
