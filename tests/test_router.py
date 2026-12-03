import asyncio
import csv
from pathlib import Path

import httpx
import pytest

from lumen.router import Route, route, rule_route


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
        ("What colour is this shirt?", Route("look", "What colour is this shirt?")),
        ("Tell me a short joke about cats.", None),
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


@pytest.mark.slow
def test_router_accuracy_on_labelled_set():
    rows = list(csv.reader((Path(__file__).parent / "data" / "router_cases.tsv").open(encoding="utf-8"), delimiter="\t"))

    async def go():
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", timeout=60) as c:
            return [await route(t, c, "qwen3-vl:2b-instruct-q4_K_M") for t, _, _ in rows]

    got = asyncio.run(go())
    acc = sum(g.action == a for g, (_, a, _) in zip(got, rows)) / len(rows)
    print(f"router accuracy {acc:.2%} on {len(rows)} cases")
    assert len(rows) >= 100 and acc >= 0.90
