import asyncio
import csv
import json
from pathlib import Path

import httpx
import pytest

from lumen.router import Route, route, rule_route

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
        ("Help me!", None),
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
    acc = sum(g.action == a for g, (_, a, _) in zip(got, rows)) / len(rows)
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
