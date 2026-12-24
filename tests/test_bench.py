import json
import wave

import numpy as np
import pytest

from lumen import bench


def test_bench_turns_handles_silent_turns(tmp_path, monkeypatch, capsys):
    """'Stop' plays no audio and logs null; it must not crash or skew the latency."""
    log = tmp_path / "data" / "logs" / "turns.jsonl"
    log.parent.mkdir(parents=True)
    rows = [{"first_audio_ms": 900.0, "barge_in": True}, {"first_audio_ms": None, "barge_in": False}]
    log.write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(bench, "ROOT", tmp_path)

    bench.bench_turns()

    out = json.loads(capsys.readouterr().out)
    assert (out["turns"], out["barge_ins"], out["first_audio_ms"]["n"]) == (2, 1, 1)


def test_spoken_folds_spelling_but_keeps_real_errors():
    same = lambda a, b: bench.wer(bench.spoken(a), bench.spoken(b))
    assert same("Convert twenty Celsius.", "Convert 20 celsius.") == 0
    assert same("Ali owes me 2000 rupees.", "Ali owes me 2,000 rupees.") == 0
    assert same("Where are my keys?", "Where are my teeth?") == 0.25


@pytest.mark.slow
def test_voice_real_ignores_the_quiet_before_speech(tmp_path, monkeypatch, speech_16k):
    """Recordings start with a pause; WER must score what the app would hear."""
    voice = tmp_path / "data" / "testsets" / "voice"
    voice.mkdir(parents=True)
    prompts = ["Can you find my glasses?", "What am I holding right now?", "Tell me a short joke about cats."]
    (voice / "prompts.txt").write_text("\n".join(prompts))
    rng = np.random.default_rng(0)
    for i, text in enumerate(prompts):
        x = np.concatenate([np.zeros(24000), speech_16k(text) * 32767, np.zeros(16000)])
        x = np.clip(x + rng.normal(0, 40, len(x)), -32768, 32767).astype(np.int16)
        with wave.open(str(voice / f"{i:03d}.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(x.tobytes())
    got = {}
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "record", lambda name, **fields: got.update({name: fields["wer"]}))

    bench.bench_voice_real()

    assert got["stt.real.moonshine-base"] <= 0.1
