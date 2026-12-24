import asyncio
from pathlib import Path
import time

import numpy as np
import pytest

from lumen.speech import Mouth, piper_voice

MODELS = Path(__file__).resolve().parent.parent / "data" / "models"


async def agen(items):
    for i in items:
        yield i


def make(play_s=0.1, synth_s=0.05):
    played = []

    def synth(s):
        time.sleep(synth_s)
        return np.full(10, len(s), np.int16)

    async def play(a):
        played.append(int(a[0]))
        await asyncio.sleep(play_s)

    return Mouth(synth, play), played


def test_order_preserved():
    m, played = make()
    asyncio.run(m.speak(agen(["a", "bb", "ccc"])))
    assert played == [1, 2, 3]


def test_synthesis_overlaps_playback():
    m, _ = make(play_s=0.1, synth_s=0.08)
    t0 = time.perf_counter()
    asyncio.run(m.speak(agen(["a", "b", "c", "d"])))
    assert time.perf_counter() - t0 < 4 * (0.1 + 0.08) * 0.8


def test_stop_ends_playback_quickly():
    m, played = make(play_s=0.2)

    async def go():
        task = asyncio.create_task(m.speak(agen(["a", "b", "c", "d"])))
        await asyncio.sleep(0.25)
        m.stop()
        await asyncio.wait_for(task, 0.3)

    asyncio.run(go())
    assert len(played) <= 2 and not m.speaking


@pytest.mark.slow
def test_piper_first_sentence_under_250ms():
    synth, sr = piper_voice(MODELS, "en_US-lessac-medium")
    synth("Ready.")
    t0 = time.perf_counter()
    a = synth("Sure, here is what I can see.")
    assert sr == 22050 and a.dtype == np.int16 and (time.perf_counter() - t0) < 0.25


@pytest.mark.slow
def test_voice_can_pick_a_speaker():
    from pathlib import Path

    from lumen.speech import piper_voice

    models = Path(__file__).resolve().parent.parent / "data" / "models"
    deep, rate = piper_voice(models, "en_GB-vctk-medium:p254")
    light, _ = piper_voice(models, "en_GB-vctk-medium:p273")
    assert rate == 22050 and len(deep("Hello there.")) != len(light("Hello there."))


@pytest.mark.parametrize("voice", ["no_such_voice", "../secrets", "en_GB-vctk-medium:p999"])
def test_unknown_voice_gives_clear_error(tmp_path, voice):
    from lumen.speech import piper_voice

    (tmp_path / "en_GB-vctk-medium.onnx").write_bytes(b"")
    (tmp_path / "en_GB-vctk-medium.onnx.json").write_text('{"speaker_id_map": {"p254": 1}}')
    with pytest.raises(ValueError, match="voice"):
        piper_voice(tmp_path, voice)
