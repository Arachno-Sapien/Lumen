"""Lumen Phase 1 voice loop entrypoint (`uv run python -m lumen`)."""

import os

# Must be set before numpy / onnxruntime / huggingface imports (docs/03, docs/05).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import asyncio
from datetime import datetime
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
from typing import AsyncIterator

import httpx
import numpy as np

from lumen.audio import Ears, Endpointer, Stt, Vad, WakeWord, default_wakeword_path, vad_model_path
from lumen.bench import append_jsonl, vram_mb
from lumen.brain import brain_from_config
from lumen.config import Config, load, profile, version_at_least
from lumen.devices import DeviceError, LaptopAudio, enter_pressed
from lumen.router import route
from lumen.speech import Mouth, piper_voice

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
TURNS_LOG = ROOT / "data" / "logs" / "turns.jsonl"
DEBUG_LOG = ROOT / "data" / "logs" / "debug.log"
OLLAMA = "http://127.0.0.1:11434"


async def handle(text: str, deps) -> AsyncIterator[str]:
    """Route and answer one transcript, yielding sentences to speak."""
    if len(re.findall(r"\w", text)) < 2:
        return

    t_route = time.perf_counter()
    r = await route(text, deps.client, deps.model)
    route_ms = (time.perf_counter() - t_route) * 1000
    if hasattr(deps, "last_route"):
        deps.last_route = r.action
        deps.last_route_ms = route_ms

    if r.action == "stop":
        return
    if r.action == "pause":
        if hasattr(deps, "paused"):
            deps.paused = True
        yield "Paused listening."
        return
    if r.action == "resume":
        if hasattr(deps, "paused"):
            deps.paused = False
        yield "Listening."
        return
    if r.action == "time":
        now = datetime.now()
        hour = now.strftime("%I").lstrip("0") or "12"
        yield f"It's {hour}:{now.strftime('%M %p')}."
        return
    if r.action == "date":
        now = datetime.now()
        yield f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}."
        return
    if r.action in ("look", "read_text", "find_object"):
        yield "I can't use the camera yet."
        return
    if r.action == "remember":
        yield "I can't remember things yet."
        return

    async for sentence in deps.brain.reply(text):
        yield sentence


def _debug_line(debug: bool, msg: str) -> None:
    if not debug:
        return
    DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
    with DEBUG_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")


async def _check_ollama(client: httpx.AsyncClient, cfg: Config, prof: dict) -> None:
    try:
        r = await client.get("/api/version", timeout=3.0)
        r.raise_for_status()
        ver = r.json().get("version", "")
        if not version_at_least(ver, (0, 40)):
            print(f"Warning: Ollama >= 0.40 required, found {ver}. Update from the tray icon.")
    except httpx.HTTPError as e:
        print(f"Warning: Ollama not reachable at {OLLAMA} ({e}).")

    try:
        used = vram_mb()
        if used > 500:
            print(f"Warning: {used} MB VRAM already in use before brain load (docs/08 D11).")
    except Exception:
        pass


async def _warm_up(stt: Stt, synth, client: httpx.AsyncClient, model: str, keep_alive: int | str) -> None:
    await asyncio.to_thread(stt.transcribe, np.zeros(8000, dtype=np.float32))
    await asyncio.to_thread(synth, "Ready.")
    try:
        await client.post(
            "/api/generate",
            json={"model": model, "prompt": "", "keep_alive": keep_alive, "options": {"num_ctx": 4096}},
            timeout=120.0,
        )
    except httpx.HTTPError:
        pass


async def run_loop(debug: bool = False) -> None:
    if debug:
        print(f"WARNING: --debug enabled; transcripts will be written to {DEBUG_LOG}")

    cfg = load(ROOT / "config.toml")
    prof = profile(cfg)
    threads = prof["threads"]

    async with httpx.AsyncClient(base_url=OLLAMA, timeout=60.0) as client:
        await _check_ollama(client, cfg, prof)

        vad = Vad(vad_model_path(), threads=threads["vad"])
        stt = Stt(MODELS / prof["stt"], threads=threads["stt"])
        wake = WakeWord(default_wakeword_path()) if cfg.wake_word else None
        synth, tts_rate = piper_voice(MODELS / f"{prof['tts']}.onnx", threads=threads["tts"])
        audio = LaptopAudio()
        brain = brain_from_config(cfg, client)

        if cfg.provider == "openai":
            print(f"Cloud chat active: {cfg.api_model} via {cfg.api_base} (images stay local={not cfg.cloud_images}).")

        await _warm_up(stt, synth, client, prof["brain"], prof["keep_alive"])

        first_audio_ts: float | None = None

        async def play_and_mark(pcm: np.ndarray) -> None:
            nonlocal first_audio_ts
            if first_audio_ts is None:
                first_audio_ts = time.perf_counter()
            await audio.play(pcm, tts_rate)

        mouth = Mouth(synth, play_and_mark)

        async def say_once(msg: str) -> None:
            async def one():
                yield msg

            await mouth.speak(one())

        await say_once("Ready.")

        deps = SimpleNamespace(
            brain=brain,
            client=client,
            model=prof["brain"],
            paused=False,
            last_route="chat",
            last_route_ms=0.0,
        )

        armed_until = 0.0
        turn_task: asyncio.Task[None] | None = None
        barge_in_flag = False
        loop = asyncio.get_running_loop()

        def on_frame(frame: np.ndarray, _prob: float) -> None:
            nonlocal armed_until, barge_in_flag
            if enter_pressed():
                armed_until = loop.time() + 10.0
            if wake is not None and not deps.paused and wake.hit(frame):
                armed_until = loop.time() + 10.0
            if ears.barge_in(mouth.speaking):
                barge_in_flag = True
                mouth.stop()
                audio.stop_playback()
                if turn_task is not None and not turn_task.done():
                    turn_task.cancel()

        ears = Ears(
            vad.prob,
            Endpointer(end_silence_ms=cfg.end_silence_ms),
            on_frame=on_frame,
        )

        async def process_utterance(utt: np.ndarray) -> None:
            nonlocal first_audio_ts, barge_in_flag
            speech_end = time.perf_counter()
            first_audio_ts = None
            barge_in_flag = False

            t_stt = time.perf_counter()
            text = await asyncio.to_thread(stt.transcribe, utt)
            stt_ms = (time.perf_counter() - t_stt) * 1000
            _debug_line(debug, f"user={text!r}")

            if len(re.findall(r"\w", text)) < 2:
                return

            first_sentence_ms: float | None = None
            spoken_parts: list[str] = []

            async def sentences():
                nonlocal first_sentence_ms
                async for s in handle(text, deps):
                    if first_sentence_ms is None:
                        first_sentence_ms = (time.perf_counter() - speech_end) * 1000
                    spoken_parts.append(s)
                    yield s

            try:
                await mouth.speak(sentences())
            except asyncio.CancelledError:
                pass
            finally:
                _debug_line(debug, f"assistant={' '.join(spoken_parts)!r}")
                first_audio_ms = (
                    (first_audio_ts - speech_end) * 1000 if first_audio_ts is not None else None
                )
                row = {
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "stt_ms": round(stt_ms, 1),
                    "route": deps.last_route,
                    "route_ms": round(deps.last_route_ms, 1),
                    "first_sentence_ms": round(first_sentence_ms, 1) if first_sentence_ms is not None else None,
                    "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
                    "barge_in": barge_in_flag,
                }
                append_jsonl(TURNS_LOG, row)

        print("Listening (say wake word or press Enter, Ctrl+C to quit)...")
        async for utt in ears.utterances(audio.frames()):
            if deps.paused and loop.time() > armed_until:
                continue
            if wake is not None and loop.time() > armed_until:
                continue
            armed_until = 0.0
            if turn_task is not None and not turn_task.done():
                turn_task.cancel()
                await asyncio.gather(turn_task, return_exceptions=True)
            turn_task = asyncio.create_task(process_utterance(utt))


def main() -> None:
    debug = "--debug" in sys.argv[1:]
    try:
        asyncio.run(run_loop(debug=debug))
    except DeviceError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
