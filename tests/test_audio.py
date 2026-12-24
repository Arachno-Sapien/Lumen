from pathlib import Path

import numpy as np
import pytest

from lumen.audio import Endpointer, Stt, Vad, vad_model_path
from lumen.config import PROFILES

MODELS = Path(__file__).resolve().parent.parent / "data" / "models"


def run(ep, probs):
    return [ep.feed(p) for p in probs]


def test_silence_never_starts():
    assert set(run(Endpointer(), [0.1] * 100)) == {None}


def test_start_after_min_speech_then_end_after_silence():
    out = run(Endpointer(), [0.9] * 5 + [0.1] * 10)
    assert out[4] == "start"
    assert out.index("end") == 5 + 9
    assert out.count("start") == 1 and out.count("end") == 1


def test_short_blip_ignored():
    assert set(run(Endpointer(), [0.9] * 3 + [0.1] * 20)) == {None}


def test_forced_end_at_max_utterance():
    out = run(Endpointer(max_utterance_ms=3200), [0.9] * 200)
    assert out.count("end") >= 1
    assert out.index("end") <= 100


def test_resets_after_end():
    ep = Endpointer()
    run(ep, [0.9] * 5 + [0.1] * 10)
    assert run(ep, [0.9] * 5)[4] == "start"


@pytest.mark.slow
def test_vad_silence_vs_speech(speech_16k):
    vad = Vad(vad_model_path())
    assert max(vad.prob(np.zeros(512, np.int16)) for _ in range(20)) < 0.2
    vad.reset()
    a = speech_16k("Where did I leave my keys?")
    probs = [vad.prob(a[i : i + 512]) for i in range(0, len(a) - 512, 512)]
    assert max(probs) > 0.5


@pytest.mark.slow
def test_vad_rejects_wrong_frame_size():
    with pytest.raises(ValueError, match="512"):
        Vad(vad_model_path()).prob(np.zeros(480, np.int16))


@pytest.mark.slow
def test_stt_transcribes_command(speech_16k):
    text = Stt(MODELS / "moonshine-base").transcribe(speech_16k("Where did I leave my keys?"))
    assert "keys" in text.lower()


import asyncio
from lumen.audio import Ears


def scripted(probs):
    it = iter(probs)
    return lambda frame: next(it)


async def frames(n):
    for _ in range(n):
        yield np.zeros(512, np.int16)


def test_ears_yields_one_utterance_with_preroll():
    probs = [0.1] * 20 + [0.9] * 10 + [0.1] * 12
    ears = Ears(scripted(probs), Endpointer())

    async def go():
        return [u async for u in ears.utterances(frames(len(probs)))]

    out = asyncio.run(go())
    assert len(out) == 1 and out[0].dtype == np.float32
    assert len(out[0]) >= (10 + 9) * 512
    assert len(out[0]) <= (20 + 10 + 10) * 512


def test_barge_in_needs_loud_sustained_speech_while_speaking():
    ears = Ears(lambda f: 0.0, Endpointer())
    for p in [0.6] * 20:
        ears.last_prob = p
        assert not ears.barge_in(speaking=True)
    hits = []
    for p in [0.9] * 7:
        ears.last_prob = p
        hits.append(ears.barge_in(speaking=True))
    assert hits[-1] and not any(hits[:-1])
    ears.last_prob = 0.99
    assert not ears.barge_in(speaking=False)


def test_ears_calls_on_start_once_per_utterance():
    probs = [0.1] * 5 + [0.9] * 10 + [0.1] * 12
    starts = []
    ears = Ears(scripted(probs), Endpointer(), on_start=lambda: starts.append(1))

    async def go():
        return [u async for u in ears.utterances(frames(len(probs)))]

    asyncio.run(go())
    assert starts == [1]


@pytest.mark.slow
def test_make_stt_uses_whisper_for_other_languages(speech_16k):
    from lumen.audio import WhisperStt, make_stt

    stt = make_stt("ur", MODELS, PROFILES["laptop-4gb"])
    assert isinstance(stt, WhisperStt)
    assert isinstance(make_stt("en", MODELS, PROFILES["laptop-4gb"]), Stt)
    en = WhisperStt(MODELS / "whisper-base", "en")
    assert "keys" in en.transcribe(speech_16k("Where did I leave my keys?")).lower()


def test_default_preroll_stays_under_what_moonshine_tolerates():
    """Over about 0.7 s of quiet before speech, Moonshine returns an empty transcript."""
    quiet, speech = [0.0] * 60, [0.9] * 20

    async def frames():
        for _ in quiet + speech + [0.0] * 12:
            yield np.zeros(512, dtype=np.int16)

    async def go():
        return [u async for u in Ears(scripted(quiet + speech + [0.0] * 12), Endpointer()).utterances(frames())]

    (utterance,) = asyncio.run(go())
    lead_ms = (len(utterance) / 512 - len(speech) - 10) * 32
    assert 160 <= lead_ms <= 512
