import asyncio
import json

import httpx

from lumen.brain import OFFLINE_REPLY, Brain, split_sentences


def test_split_first_sentence_early_and_skips_abbreviation():
    out = list(split_sentences(["Sure. Dr. Smith ", "is in room four today. Bye"]))
    assert out == ["Sure.", "Dr. Smith is in room four today.", "Bye"]


def test_split_handles_question_and_exclaim():
    assert list(split_sentences(["Is it on? ", "Yes it is definitely on! ok"])) == [
        "Is it on?",
        "Yes it is definitely on!",
        "ok",
    ]


def test_split_speaks_printed_text_line_by_line():
    label = ["Amoxicillin 500 mg\nTake one capsule three times a day\n", "Exp 08/2027"]
    assert list(split_sentences(label)) == ["Amoxicillin 500 mg", "Take one capsule three times a day", "Exp 08/2027"]


def test_split_never_emits_empty():
    assert list(split_sentences(["", "   "])) == []


def ollama_stream(*parts):
    lines = [json.dumps({"message": {"content": p}, "done": False}) for p in parts]
    lines.append(json.dumps({"message": {"content": ""}, "done": True}))
    return httpx.MockTransport(lambda req: httpx.Response(200, content="\n".join(lines).encode()))


def collect(brain, text, image=None):
    async def go():
        return [s async for s in brain.reply(text, image)]

    return asyncio.run(go())


def test_reply_streams_sentences_and_keeps_text_history():
    b = Brain(httpx.AsyncClient(transport=ollama_stream("Two cats. ", "They are asleep on a sofa.")), "m")
    assert collect(b, "what is this", image="QUJD") == ["Two cats.", "They are asleep on a sofa."]
    assert b.history[-2] == {"role": "user", "content": "what is this"}
    assert b.history[-1]["content"] == "Two cats. They are asleep on a sofa."
    assert all("images" not in m for m in b.history)


def test_history_is_capped():
    b = Brain(httpx.AsyncClient(transport=ollama_stream("Ok.")), "m", history_turns=2)
    for i in range(5):
        collect(b, f"q{i}")
    assert len(b.history) == 4 and b.history[0]["content"] == "q3"


def test_offline_reply_when_ollama_down():
    def boom(req):
        raise httpx.ConnectError("refused")

    b = Brain(httpx.AsyncClient(transport=httpx.MockTransport(boom)), "m")
    assert collect(b, "hello") == [OFFLINE_REPLY]


from lumen.brain import FALLBACK_NOTE


def sse(*parts, usage=None):
    rows = [{"choices": [{"delta": {"content": p}}]} for p in parts]
    if usage:
        rows.append({"choices": [], "usage": usage})
    return ("\n\n".join(f"data: {json.dumps(r)}" for r in rows) + "\n\ndata: [DONE]\n\n").encode()


def cloud(handler, **kw):
    return Brain(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        "gpt-x",
        provider="openai",
        api_base="https://api.example.com/v1",
        api_key="sk-test",
        **kw,
    )


def test_openai_provider_streams_and_records_usage():
    seen = {}

    def handler(req):
        seen["auth"], seen["url"], seen["body"] = (
            req.headers["authorization"],
            str(req.url),
            json.loads(req.content),
        )
        return httpx.Response(
            200,
            content=sse(
                "Hello there. ",
                "How can I help today?",
                usage={"prompt_tokens": 50, "completion_tokens": 9},
            ),
        )

    b = cloud(handler)
    assert collect(b, "hi") == ["Hello there.", "How can I help today?"]
    assert seen["auth"] == "Bearer sk-test" and seen["url"].endswith("/chat/completions")
    assert seen["body"]["stream"] is True and seen["body"]["max_tokens"] == 200
    assert b.last_usage == {"prompt_tokens": 50, "completion_tokens": 9}
    assert "sk-test" not in repr(b)


def test_cloud_failure_falls_back_to_local_once():
    def boom(req):
        raise httpx.ConnectError("no internet")

    local = Brain(httpx.AsyncClient(transport=ollama_stream("Local answer here.")), "m")
    assert collect(cloud(boom, fallback=local), "hi") == [FALLBACK_NOTE, "Local answer here."]


def test_images_stay_local_unless_allowed():
    sent = []

    def handler(req):
        sent.append(req)
        return httpx.Response(200, content=sse("cloud"))

    local = Brain(httpx.AsyncClient(transport=ollama_stream("Two cats on a sofa.")), "m")
    assert collect(cloud(handler, fallback=local), "what is this", image="QUJD") == [
        "Two cats on a sofa."
    ]
    assert sent == []


def test_images_sent_as_data_url_when_allowed():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, content=sse("Two cats."))

    collect(cloud(handler, allow_images=True), "what is this", image="QUJD")
    parts = seen["body"]["messages"][-1]["content"]
    assert {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}} in parts


import pytest
from lumen.brain import brain_from_config
from lumen.config import Config


def test_brain_from_config_missing_env_raises_without_secret(monkeypatch):
    monkeypatch.delenv("LUMEN_API_KEY", raising=False)
    cfg = Config(provider="openai", api_base="https://api.example.com/v1", api_model="gpt-x")
    with pytest.raises(ValueError, match="LUMEN_API_KEY"):
        brain_from_config(cfg, httpx.AsyncClient())


def test_history_keeps_the_question_not_the_notes_sent_with_it():
    b = Brain(httpx.AsyncClient(transport=ollama_stream("Better not.")), "m")

    async def go():
        return [s async for s in b.reply("Can Sara eat this? Notes: allergic to peanuts", said="Can Sara eat this?")]

    asyncio.run(go())
    assert b.history[0]["content"] == "Can Sara eat this?"
    b.clear_history()
    assert b.history == []


def test_a_reply_being_given_while_the_history_is_cleared_is_not_kept():
    b = Brain(httpx.AsyncClient(transport=ollama_stream("Your code is 4512. ", "Anything else you need?")), "m")

    async def go():
        async for _ in b.reply("what's my code"):
            b.clear_history()  # the user deletes the note while it's being read out

    asyncio.run(go())
    assert b.history == []
    collect(b, "hello")
    assert len(b.history) == 2
