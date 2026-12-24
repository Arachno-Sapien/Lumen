"""Experiments behind the numbers in docs/02 and docs/09.

    uv run python scripts/experiments.py preroll             # empty transcripts vs quiet before speech
    uv run python scripts/experiments.py bargein             # time to detect an interruption
    uv run python scripts/experiments.py gpuidle             # router latency vs idle time before it (needs Ollama)
    uv run python scripts/experiments.py wakeecho            # does "hey Jarvis" get through Lumen's own voice?
    uv run python scripts/experiments.py realvoice           # your recordings: heard text and chosen action (needs Ollama)
    uv run python scripts/experiments.py battery NAME [MIN]  # drain while unplugged; run Lumen yourself in another terminal
    uv run python scripts/experiments.py rehearse OUT.jsonl  # 33 turns through the real loop (needs Ollama, ~2.5 min)

Except for realvoice, Piper speaks the prompts, so these measure the pipeline, not real-microphone accuracy.
"""
import asyncio
import dataclasses
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import lumen.__main__ as app  # first: sets the thread environment variables

import numpy as np
from record_testset import DEFAULT_PROMPTS
from scipy.signal import resample_poly

from lumen.audio import Stt, Vad, vad_model_path
from lumen.bench import stats, wer
from lumen.speech import piper_voice

FRAME = 512
rng = np.random.default_rng(0)


def make_speaker():
    synth, _ = piper_voice(app.MODELS, "en_US-lessac-medium", 3)

    def say(text: str) -> np.ndarray:
        """16 kHz speech with the silence at both ends trimmed off."""
        a = resample_poly(synth(text).astype(np.float32), 320, 441)
        loud = np.flatnonzero(np.abs(a) > 300)
        return a[loud[0] : loud[-1] + 1]

    return say


def to_frames(a: np.ndarray, noise_rms: float) -> np.ndarray:
    a = np.pad(a, (0, -len(a) % FRAME))
    return np.clip(a + rng.normal(0, noise_rms, len(a)), -32768, 32767).astype(np.int16).reshape(-1, FRAME)


def preroll() -> None:
    say, stt = make_speaker(), Stt(app.MODELS / "moonshine-base", 4)
    clips = {t: say(t) for t in DEFAULT_PROMPTS}
    for noise in (8, 80):
        for lead in (0, 5, 10, 16, 24, 32, 42):
            heard = {t: stt.transcribe(to_frames(np.concatenate([np.zeros(lead * FRAME), a, np.zeros(10 * FRAME)]), noise).ravel().astype(np.float32) / 32768) for t, a in clips.items()}
            empty = sum(len(h) < 2 for h in heard.values())
            print(f"noise_rms={noise} lead_ms={lead * 32} empty={empty}/{len(clips)} wer={np.mean([wer(t, h) for t, h in heard.items()]):.3f}", flush=True)


def bargein() -> None:
    say, vad = make_speaker(), Vad(vad_model_path(), 1)
    first = {n: [] for n in (3, 4, 5, 6, 7)}
    for t in DEFAULT_PROMPTS:
        vad.reset()
        streak, seen = 0, set()
        for i, f in enumerate(to_frames(np.concatenate([np.zeros(32 * FRAME), say(t)]), 20)):
            streak = streak + 1 if vad.prob(f) >= 0.8 else 0
            for n in first:
                if streak >= n and n not in seen:
                    seen.add(n)
                    first[n].append((i + 1 - 32) * 32)
    for n, v in first.items():
        print(f"frames={n} detected={len(v)}/{len(DEFAULT_PROMPTS)} ms={stats(v)} within_300ms={sum(x <= 300 for x in v)}")


def wakeecho() -> None:
    """Mix "Hey Jarvis" with a long spoken answer at different loudness, 20 tries each."""
    from lumen.audio import WakeWord, default_wakeword_path

    say, wake = make_speaker(), WakeWord(default_wakeword_path())
    answer = say("The sky looks blue because air scatters short blue waves of sunlight much more than long red ones, "
                 "so blue light reaches your eyes from every direction while you look up on a clear day.")
    level = 200.0  # RMS of the author's real recordings
    for echo in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        delays, false = [], 0
        for _ in range(20):
            call, at = say("Hey Jarvis."), 40 + int(rng.integers(0, 100))
            mix = answer / np.sqrt(np.mean(answer**2)) * level * echo
            mix = np.concatenate([mix, np.zeros(FRAME * 60)])
            start = at * FRAME
            mix[start : start + len(call)] += call / np.sqrt(np.mean(call**2)) * level
            wake.hit(np.zeros(16000 * 3, dtype=np.int16))  # flush the last try
            hits = [i for i, f in enumerate(to_frames(mix, 20)) if wake.hit(f)]
            end = at + len(call) / FRAME
            false += any(i < at for i in hits)
            good = [i + 1 - end for i in hits if at <= i <= end + 20]
            if good:
                delays.append(good[0] * 32)
        print(f"echo_vs_voice={echo} heard={len(delays)}/20 false_before={false} ms_after_phrase={stats(delays) if delays else None}", flush=True)


def gpuidle() -> None:
    import subprocess

    import httpx

    from lumen.config import PROFILES
    from lumen.router import llm_route

    asks = ["Is the door open?", "How do birds fly?", "Which shirt is darker?", "Tell me about Mars.", "Is this banana ripe?",
            "Who wrote Hamlet?", "How far is the moon?", "Is the heater on?", "Name a good fruit.", "Why do we sleep?"]
    clock = ["nvidia-smi", "--query-gpu=clocks.sm,pstate", "--format=csv,noheader"]

    async def go():
        async with httpx.AsyncClient(base_url=app.OLLAMA, timeout=120) as c:
            await llm_route("Warm up.", c, PROFILES["laptop-4gb"]["brain"])
            for gap in (0, 1, 3):
                times, state = [], "not recorded"
                for q in asks:
                    await asyncio.sleep(gap)
                    if gap:  # reading the clock takes time itself, so skip it for back-to-back calls
                        state = subprocess.run(clock, capture_output=True, text=True).stdout.strip()
                    t0 = time.perf_counter()
                    await llm_route(q, c, PROFILES["laptop-4gb"]["brain"])
                    times.append((time.perf_counter() - t0) * 1000)
                print(f"idle_s={gap} router_ms={stats(times)} gpu_before={state}")

    asyncio.run(go())


def realvoice() -> None:
    """Transcribe data/testsets/voice, route each transcript, and compare with routing the written prompt."""
    import wave

    import httpx

    from lumen.bench import app_hears, spoken
    from lumen.config import PROFILES
    from lumen.router import route, rule_route

    voice = ROOT / "data" / "testsets" / "voice"
    prompts = [t.strip() for t in (voice / "prompts.txt").read_text(encoding="utf-8").splitlines() if t.strip()]
    rows = (line.split("\t") for line in (ROOT / "tests" / "data" / "router_cases.tsv").read_text(encoding="utf-8").splitlines())
    labels = {r[0]: r[1] for r in rows}
    stt, heard, answered = Stt(app.MODELS / "moonshine-base", 4), [], []
    for i in range(len(prompts)):
        with wave.open(str(voice / f"{i:03d}.wav"), "rb") as w:
            heard.append(stt.transcribe(app_hears(np.frombuffer(w.readframes(w.getnframes()), np.int16))))

    async def count(resp):
        answered.append(resp.status_code == 200)

    async def go():
        async with httpx.AsyncClient(base_url=app.OLLAMA, timeout=60, event_hooks={"response": [count]}) as c:
            return [(await route(t, c, PROFILES["laptop-4gb"]["brain"])).action for t in prompts + heard]

    actions = asyncio.run(go())
    assert sum(answered) == sum(rule_route(t) is None for t in prompts + heard), "Ollama did not answer every call"
    n = len(prompts)
    want = [labels.get(t, a) for t, a in zip(prompts, actions[:n])]
    errs = np.array([wer(spoken(t), spoken(h)) for t, h in zip(prompts, heard)])
    for t, h, w, got, e in zip(prompts, heard, want, actions[n:], errs):
        if e or got != w:
            print(f"{t} -> {h} | want {w}, got {got}")
    lo, hi = np.percentile([rng.choice(errs, n).mean() for _ in range(5000)], [2.5, 97.5])
    print(f"wer_norm={errs.mean():.3f} (95% {lo:.3f} to {hi:.3f}) action_right={sum(a == w for a, w in zip(actions[n:], want))}/{n}")


def battery(name: str, minutes: float) -> None:
    """Log how fast the battery drains. It opens no microphone or camera: it only reads the battery."""
    import json
    import subprocess

    import psutil

    from lumen.bench import append_jsonl

    ask = ("$b = Get-CimInstance -Namespace root/wmi BatteryStatus; $f = Get-CimInstance -Namespace root/wmi BatteryFullChargedCapacity; "
           "@{mwh = $b.RemainingCapacity; full = $f.FullChargedCapacity} | ConvertTo-Json -Compress")

    def read() -> dict:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, text=True, timeout=30).stdout
        return json.loads(out)

    if psutil.sensors_battery() is None or psutil.sensors_battery().power_plugged:
        sys.exit("Unplug the charger first.")
    first, t0 = read(), time.monotonic()
    print(f"{name}: {minutes:g} minutes. Keep the screen brightness fixed and leave the laptop alone.")
    while time.monotonic() - t0 < minutes * 60:
        time.sleep(min(10.0, minutes * 60))
        if psutil.sensors_battery().power_plugged:
            sys.exit("The charger was plugged in, so this run doesn't count.")
    last, hours = read(), (time.monotonic() - t0) / 3600
    watts = (first["mwh"] - last["mwh"]) / 1000 / hours
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name, "minutes": round(hours * 60, 1), "watts": round(watts, 2),
           "percent_per_hour": round(watts * 1e5 / first["full"], 1), "full_mwh": first["full"]}
    append_jsonl(ROOT / "data" / "logs" / "battery.jsonl", row)
    print(row)


def rehearse(out: Path) -> None:
    """Run the real loop with a fake mic and speaker, in real time, timing it independently."""
    out.write_text("")  # start again, but not as a first run, which would begin with the introduction
    say = make_speaker()
    cmds = [p for p in DEFAULT_PROMPTS if p not in ("Pause listening.", "Resume listening.")]
    cmds = cmds[:15] + cmds[-12:]
    interrupted = ["Give me one tip for staying focused while studying.", "Why is the sky blue?", "How do I boil a soft egg?"]
    clips = {t: to_frames(say(t), 0) for t in {*cmds, *interrupted, "What time is it?"}}
    enter = False
    started = stopped = None
    ended, playing, full_length = 0.0, False, False
    first_audio, barge = [], []

    def enter_pressed() -> bool:
        nonlocal enter
        was, enter = enter, False
        return was

    class FakeAudio:
        async def frames(self):
            nonlocal enter, started, stopped, full_length
            due = time.perf_counter()

            async def tick(block):
                nonlocal due
                due += FRAME / 16000
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
                return block

            async def quiet(until, limit):
                end = time.perf_counter() + limit
                while time.perf_counter() < end and not until():
                    yield await tick(rng.normal(0, 8, FRAME).astype(np.int16))

            def settled():
                return not playing and time.perf_counter() - ended > 1.0

            async for b in quiet(lambda: False, 1.0):
                yield b
            for text in cmds:
                enter, started = True, None
                for b in clips[text]:
                    yield await tick(b)
                spoke = time.perf_counter()
                async for b in quiet(lambda: started, 8):
                    yield b
                first_audio.append((started - spoke) * 1000 if started else None)
                async for b in quiet(settled, 25):
                    yield b
            full_length = True
            for text in interrupted:
                enter, started = True, None
                for b in clips[text]:
                    yield await tick(b)
                async for b in quiet(lambda: started, 8):
                    yield b
                async for b in quiet(lambda: False, 0.5):
                    yield b
                started = stopped = None
                onset = time.perf_counter()
                for b in clips["What time is it?"]:
                    yield await tick(b)
                async for b in quiet(lambda: started, 8):
                    yield b
                barge.append((stopped - onset) * 1000 if stopped else None)
                async for b in quiet(settled, 25):
                    yield b

        async def play(self, pcm, rate):
            nonlocal started, playing, ended
            started, playing = started or time.perf_counter(), True
            try:
                await asyncio.sleep(len(pcm) / rate if full_length else min(0.3, len(pcm) / rate))
            finally:
                playing, ended = False, time.perf_counter()

        def stop_playback(self):
            nonlocal stopped
            stopped = stopped or time.perf_counter()

    class StockPhoto:
        """Never the real webcam: a rehearsal must not photograph whoever is in the room."""

        async def frame(self):
            import cv2

            return cv2.imread(str(app.MODELS / "coco-000000039769.jpg"))

        def close(self):
            pass

    app.LaptopAudio, app.enter_pressed, app.TURNS_LOG, app.Camera = FakeAudio, enter_pressed, out, StockPhoto
    app.MEMORY_DB, app.stored_key = Path(tempfile.mkdtemp()) / "memory.db", lambda: "0" * 64  # not the user's notes
    real_load = app.load  # this fake room has no echo, like headphones, so talking over Lumen is on
    app.load = lambda path: dataclasses.replace(real_load(path), voice_interrupt=True)
    asyncio.run(app.run_loop())
    heard = [x for x in first_audio if x is not None]
    print(f"answered={len(heard)}/{len(cmds)} first_audio_ms={stats(heard)} barge_in_stop_ms={[x and round(x) for x in barge]} logged_turns={len(out.read_text().splitlines())}/{len(cmds) + 2 * len(interrupted)}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["rehearse"] and len(sys.argv) == 3:
        rehearse(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["battery"] and len(sys.argv) in (3, 4):
        battery(sys.argv[2], float(sys.argv[3]) if len(sys.argv) == 4 else 30.0)
    elif sys.argv[1:] in (["preroll"], ["bargein"], ["gpuidle"], ["realvoice"], ["wakeecho"]):
        {"preroll": preroll, "bargein": bargein, "gpuidle": gpuidle, "realvoice": realvoice, "wakeecho": wakeecho}[sys.argv[1]]()
    else:
        sys.exit(__doc__)
