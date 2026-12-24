import asyncio
import time

import numpy as np
import pytest

from lumen.__main__ import handle, strip_wake


class Deps:
    def __init__(self):
        self.brain_calls = 0

        class B:
            async def reply(_, text, image_b64=None):
                self.brain_calls += 1
                yield "Hi."

        self.brain = B()
        self.client = None
        self.model = "m"


def run(text, deps):
    async def go():
        return [s async for s in handle(text, deps)]

    return asyncio.run(go())


def test_noise_transcript_ignored():
    d = Deps()
    assert run("", d) == [] and run(" a ", d) == [] and d.brain_calls == 0


def test_camera_actions_not_yet():
    assert run("Where did I leave my keys?", Deps()) == ["I can't use the camera yet."]


def test_time_is_answered_locally():
    d = Deps()
    out = run("What time is it?", d)
    assert d.brain_calls == 0 and out and "It's" in out[0]


from lumen.__main__ import Gate


def test_unarmed_utterance_dropped():
    assert not Gate().should_process(now=5.0)


def test_enter_or_wake_arms_for_ten_seconds():
    g = Gate()
    g.arm(now=0.0)
    assert g.should_process(now=9.0) and not Gate().should_process(now=9.0)
    g2 = Gate()
    g2.arm(now=0.0)
    assert not g2.should_process(now=10.5)


def test_own_voice_is_not_a_command():
    g = Gate()
    g.arm(now=0.0)
    g.utterance_started(now=1.0, speaking=True)
    assert not g.should_process(now=2.0)


def test_barge_in_command_is_processed():
    g = Gate()
    g.turn_started()
    g.utterance_started(now=1.0, speaking=True)
    g.barge_in(now=1.3)
    assert g.should_process(now=2.5)


import json
import httpx
from lumen.__main__ import foreign_vram_mb, release_brain


def test_release_brain_sends_keep_alive_zero():
    seen = {}

    def handler(req):
        seen["path"], seen["body"] = req.url.path, json.loads(req.content)
        return httpx.Response(200, json={})

    async def go():
        async with httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(handler)) as c:
            await release_brain(c, "m")

    asyncio.run(go())
    assert seen == {"path": "/api/generate", "body": {"model": "m", "keep_alive": 0}}


def test_release_brain_ignores_ollama_down():
    def boom(req):
        raise httpx.ConnectError("down")

    async def go():
        async with httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(boom)) as c:
            await release_brain(c, "m")

    asyncio.run(go())


def test_foreign_vram_excludes_ollama_models():
    ps = {"models": [{"name": "qwen3-vl:2b", "size_vram": 2600 * 2**20}]}
    assert foreign_vram_mb(2893, ps) == 293
    assert foreign_vram_mb(100, ps) == 0


from lumen.__main__ import SORRY, safe_sentences


def test_safe_sentences_turns_crash_into_apology():
    async def broken():
        yield "First."
        raise ValueError("bad json")

    async def go():
        return [s async for s in safe_sentences(broken())]

    assert asyncio.run(go()) == ["First.", SORRY]


@pytest.mark.parametrize(
    "heard,command",
    [
        ("Hey Jarvis, what time is it?", "what time is it?"),
        ("Hey, Jarvis. Remember that I parked on level three.", "Remember that I parked on level three."),
        ("Hey Jarvis", ""),
        ("Who is Jarvis in Iron Man?", "Who is Jarvis in Iron Man?"),
    ],
)
def test_strip_wake(heard, command):
    assert strip_wake(heard) == command


@pytest.mark.slow
def test_run_loop_hears_commands_after_quiet(monkeypatch, tmp_path, speech_16k):
    """Real models, fake mic and speaker, real time: wake word, long quiet, honest latency."""
    import lumen.__main__ as app

    rng = np.random.default_rng(0)
    played: list[float] = []
    true_ms: list[float] = []

    def pcm(text):
        a = speech_16k(text) * 32768
        loud = np.flatnonzero(np.abs(a) > 300)
        return a[loud[0] : loud[-1] + 1]

    def quiet(seconds):
        return np.zeros(int(seconds * 16000))

    turns = [
        np.concatenate([quiet(2), pcm("Hey Jarvis, what time is it?")]),
        np.concatenate([quiet(2), pcm("Hey Jarvis."), quiet(0.6), pcm("What is today's date?")]),
    ]

    class FakeAudio:
        async def frames(self):
            due = time.perf_counter()
            for speech in turns:
                n_speech = -(-len(speech) // 512)
                x = np.concatenate([speech, quiet(4)])
                x = np.clip(x + rng.normal(0, 40, len(x)), -32768, 32767).astype(np.int16)
                before = len(played)
                for i in range(len(x) // 512):
                    due += 0.032
                    await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    if i == n_speech:
                        spoke_until = time.perf_counter()
                    yield x[i * 512 : (i + 1) * 512]
                true_ms.append((played[before] - spoke_until) * 1000 if len(played) > before else -1)

        async def play(self, audio, rate):
            played.append(time.perf_counter())
            await asyncio.sleep(len(audio) / rate)

        def stop_playback(self):
            pass

    monkeypatch.setattr(app, "LaptopAudio", FakeAudio)
    monkeypatch.setattr(app, "TURNS_LOG", tmp_path / "turns.jsonl")
    monkeypatch.setattr(app, "enter_pressed", lambda: False)
    asyncio.run(app.run_loop())

    rows = [json.loads(line) for line in (tmp_path / "turns.jsonl").read_text().splitlines()]
    assert [r["route"] for r in rows] == ["time", "date"]
    for row, real in zip(rows, true_ms):
        assert row["first_audio_ms"] == pytest.approx(real, abs=150)
