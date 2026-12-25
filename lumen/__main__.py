"""Lumen's voice loop (`uv run python -m lumen`)."""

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
from typing import AsyncIterator, Callable

import httpx
import numpy as np
import psutil

from lumen.audio import Ears, Endpointer, Vad, WakeWord, default_wakeword_path, make_stt, vad_model_path
from lumen.bench import append_jsonl, vram_mb
from lumen.brain import brain_from_config
from lumen.config import Config, load, profile, version_at_least
from lumen.devices import Camera, DeviceError, LaptopAudio, enter_pressed, keep_loaded
from lumen.find import Detector, Embedder
from lumen.memory import Memory, stored_key, to_user, turn as memory_turn
from lumen.router import route
from lumen.safety import HAZARDS, asks_permission, guard
from lumen.speech import Mouth, piper_voice
from lumen.teach import Finder
from lumen.vision import READ_PROMPT, encode, look_prompt, problem

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
TURNS_LOG = ROOT / "data" / "logs" / "turns.jsonl"
DEBUG_LOG = ROOT / "data" / "logs" / "debug.log"
MEMORY_DB = ROOT / "data" / "memory.db"
OLLAMA = "http://127.0.0.1:11434"
SORRY = "Sorry, something went wrong with that one."
# Spoken on the first run, and whenever someone asks "What can you do?".
WELCOME = (
    "Hello, I'm Lumen. To talk to me, say hey Jarvis and then your question, or press Enter first.",
    "On the phone page, press the Talk button instead.",
    "Ask what's in front of you, or say read this, and I'll take one picture and tell you.",
    "I can find things, like: where is my phone?",
    "I can remember notes and remind you: say remember that, or remind me to.",
    "I don't keep your voice or your pictures.",
    "I make mistakes, so check medicine, money and traffic another way. I can't call for help in an emergency.",
    "To hear this again, ask: what can you do?",
)
_WAKE_RX = re.compile(r"^\W*(?:hey|hi|hay)\W+jarvis\b\W*", re.I)


def strip_wake(text: str) -> str:
    """Drop a leading wake phrase so the router sees only the command."""
    return _WAKE_RX.sub("", text)


async def safe_sentences(
    gen: AsyncIterator[str], on_error: Callable[[str], None] | None = None
) -> AsyncIterator[str]:
    """Pass sentences through; convert non-cancellation exceptions into a spoken apology."""
    try:
        async for sentence in gen:
            yield sentence
    except asyncio.CancelledError:
        raise
    except Exception as e:
        err_name = type(e).__name__
        print(f"Turn error: {err_name}", file=sys.stderr)
        if on_error is not None:
            on_error(err_name)
        yield SORRY


class Gate:
    """Single listening gate governing push-to-talk, wake word, echo, and barge-in."""

    def __init__(self) -> None:
        self._armed_until: float = -1.0
        self._echo: bool = False

    def arm(self, now: float, seconds: float = 10.0) -> None:
        self._armed_until = max(self._armed_until, now + seconds)

    def utterance_started(self, now: float, speaking: bool) -> None:
        self._echo = speaking

    def barge_in(self, now: float, seconds: float = 10.0) -> None:
        self._echo = False
        self.arm(now, seconds)

    def should_process(self, now: float) -> bool:
        return (not self._echo) and now <= self._armed_until

    def turn_started(self) -> None:
        self._armed_until = -1.0
        self._echo = False


async def handle(text: str, deps) -> AsyncIterator[str]:
    """Route and answer one transcript, yielding sentences to speak."""
    if len(re.findall(r"\w", text)) < 2:
        return

    pending = getattr(deps, "pending", None)
    if pending is not None:  # Lumen just asked a question: is this the answer?
        deps.pending = None
        answer = pending(text) if time.monotonic() <= deps.pending_until else None
        if answer is not None:
            deps.last_route, deps.last_route_ms = "answer", 0.0
            async for sentence in answer:
                yield sentence
            return

    t_route = time.perf_counter()
    r = await route(text, deps.client, deps.model, keep_loaded(getattr(deps, "keep_alive", -1)))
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
    if r.action == "help":
        for sentence in WELCOME:
            yield sentence
        return
    if r.action == "stop_looking":
        deps.camera.close()
        yield "The camera is off."
        return
    if r.action in ("look", "read_text"):
        reading = r.action == "read_text"
        t_frame = time.perf_counter()
        try:
            img = await deps.camera.frame()
            deps.frame_ms = (time.perf_counter() - t_frame) * 1000
        except DeviceError as e:
            yield str(e)
            return
        bad = problem(img, reading)
        if bad:
            yield bad
            return
        prompt = READ_PROMPT if reading else HAZARDS if asks_permission(text) else look_prompt(text)
        async for sentence in guard(text, deps.brain.reply(prompt, encode(img), 400 if reading else 200, said=text)):
            yield sentence
        return
    if r.action in ("find_object", "guide", "teach"):
        name = re.sub(r"^(?:my|the|a|an)\s+", "", r.arg, flags=re.I)
        whose = "your" if re.search(r"\bmy\b", text, re.I) else "the"
        f = deps.finder
        steps = f.teach(name) if r.action == "teach" else (f.guide if r.action == "guide" else f.find)(name, whose)
        async for sentence in steps:
            yield sentence
        return
    if r.action in ("remember", "recall", "list_facts", "forget", "remind", "list_reminders"):
        async for sentence in memory_turn(r.action, r.arg, text, deps, datetime.now()):
            yield sentence
        return

    brain, prompt = deps.brain, text
    notes = deps.memory.search(text) if getattr(deps, "memory", None) else []
    if notes:
        prompt += "\n\nNotes I asked you to remember. Use them only if they help answer:\n" + "\n".join(f"- {t}" for _, t in notes)
        if not deps.cloud_memory and getattr(brain, "fallback", None):
            brain = brain.fallback  # notes never go to a cloud model unless the user allowed it
    async for sentence in guard(text, brain.reply(prompt, said=text), camera=False):
        yield sentence


def _debug_line(debug: bool, msg: str) -> None:
    if not debug:
        return
    DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
    with DEBUG_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")


def foreign_vram_mb(used_mb: int, ps: dict) -> int:
    """Return VRAM used by non-Ollama apps, excluding models Ollama has loaded."""
    ollama_mb = sum(m.get("size_vram", 0) for m in ps.get("models", [])) / (2**20)
    return max(0, round(used_mb - ollama_mb))


async def release_brain(client: httpx.AsyncClient, model: str) -> None:
    """Unload the brain model from Ollama VRAM on exit."""
    try:
        await client.post("/api/generate", json={"model": model, "keep_alive": 0}, timeout=5.0)
    except httpx.HTTPError:
        pass


def open_to_network(connections) -> bool:
    """True if Ollama accepts connections from other computers, not only from this one (docs/05)."""
    return any(c.status == "LISTEN" and c.laddr.port == 11434 and c.laddr.ip in ("0.0.0.0", "::") for c in connections)


async def _check_ollama(client: httpx.AsyncClient, cfg: Config, prof: dict) -> None:
    try:
        r = await client.get("/api/version", timeout=3.0)
        r.raise_for_status()
        ver = r.json().get("version", "")
        if not version_at_least(ver, (0, 40)):
            print(f"Warning: Ollama >= 0.40 required, found {ver}. Update from the tray icon.")
    except httpx.HTTPError as e:
        print(f"\nWARNING: Ollama isn't answering ({type(e).__name__}), so Lumen can't answer most questions.")
        print("Quit Ollama from the tray icon near the clock and open it again. Lumen can stay open.\n")
    if open_to_network(psutil.net_connections("tcp")):
        print("WARNING: other devices on your network can use Ollama. Turn that off in the Ollama app's settings.")

    try:
        ps_resp = await client.get("/api/ps", timeout=3.0)
        ps = ps_resp.json() if ps_resp.status_code == 200 else {}
    except httpx.HTTPError:
        ps = {}

    try:
        foreign = foreign_vram_mb(vram_mb(), ps)
        if foreign > 500:
            print(f"Warning: {foreign} MB VRAM used by other apps before brain load (docs/08 D11).")
    except Exception:
        pass


async def _warm_up(stt, synth, client: httpx.AsyncClient, model: str, keep_alive: int | str) -> None:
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


async def run_loop(debug: bool = False, phone: bool = False, pair: bool = False) -> None:
    if debug:
        print(f"WARNING: --debug enabled; transcripts will be written to {DEBUG_LOG}")

    cfg = load(ROOT / "config.toml")
    prof = profile(cfg)
    threads = prof["threads"]

    camera = Camera()
    memory = reminder_task = web_task = None
    async with httpx.AsyncClient(base_url=OLLAMA, timeout=60.0) as client:
        try:
            await _check_ollama(client, cfg, prof)

            vad = Vad(vad_model_path(), threads=threads["vad"])
            stt = make_stt(cfg.language, MODELS, prof)
            wake = WakeWord(default_wakeword_path()) if cfg.wake_word else None
            synth, tts_rate = piper_voice(MODELS, cfg.voice or prof["tts"], threads=threads["tts"])
            memory = Memory(MEMORY_DB, stored_key())
            audio, pressed = LaptopAudio(), enter_pressed
            if phone:
                from lumen import server

                audio = camera = server.Phone()
                pressed = audio.pressed
                audio.online = cfg.api_model if cfg.provider == "openai" else ""
                pairing = server.Pairing(memory)
                address = cfg.phone_url or await asyncio.to_thread(server.tailscale_url)
                web_task = asyncio.create_task(server.serve(server.build(audio, pairing, server.origins_for(address))))
                if pair or not memory.devices():
                    server.show_pairing(address, pairing.new_token())
                elif address:
                    print(f"Phone page: {address}")
            brain = brain_from_config(cfg, client)
            finder = Finder(camera, Detector(MODELS), Embedder(MODELS), memory, client, prof["brain"], cfg)

            if cfg.provider == "openai":
                print(f"Cloud chat active: {cfg.api_model} via {cfg.api_base} (images stay local={not cfg.cloud_images}).")

            await _warm_up(stt, synth, client, prof["brain"], prof["keep_alive"])

            first_audio_ts: float | None = None

            async def play_and_mark(pcm: np.ndarray) -> None:
                nonlocal first_audio_ts
                if first_audio_ts is None:
                    first_audio_ts = time.perf_counter() + getattr(audio, "latency", 0.0)
                await audio.play(pcm, tts_rate)

            mouth = Mouth(synth, play_and_mark)

            async def show(who: str, text: str) -> None:
                if phone:
                    await audio.show(who, text)

            async def say_once(*sentences: str) -> None:
                async def each():
                    for s in sentences:
                        await show("Lumen", s)
                        yield s

                await mouth.speak(each())

            async def welcome() -> None:
                if phone:
                    await audio.here.wait()  # nobody hears it before the page is open
                await say_once(*WELCOME)

            await say_once("Ready.")

            deps = SimpleNamespace(
                brain=brain,
                client=client,
                model=prof["brain"],
                keep_alive=prof["keep_alive"],
                frame_ms=None,
                camera=camera,
                memory=memory,
                finder=finder,
                cloud_memory=cfg.cloud_memory,
                pending=None,
                pending_until=0.0,
                paused=False,
                last_route="chat",
                last_route_ms=0.0,
            )

            gate = Gate()
            turn_task: asyncio.Task[None] | None = None
            barge_in_flag = False
            last_wake = -10.0
            loop = asyncio.get_running_loop()

            def interrupt(now: float) -> None:
                nonlocal barge_in_flag
                barge_in_flag = True
                deps.pending = None  # a question that was cut off can't be answered
                gate.barge_in(now)
                mouth.stop()
                audio.stop_playback()
                if turn_task is not None and not turn_task.done():
                    turn_task.cancel()

            def on_frame(frame: np.ndarray, _prob: float) -> None:
                nonlocal last_wake
                now = loop.time()
                entered = pressed()
                woke = wake is not None and not deps.paused and wake.hit(frame)
                just_woke = woke and now - last_wake > 1.0  # one phrase scores on many frames
                if woke:
                    last_wake = now
                if mouth.speaking and deps.last_route == "help":
                    just_woke = False  # the welcome says the wake phrase itself; Enter still stops it
                if (entered or just_woke) and mouth.speaking:
                    interrupt(now)
                    ears.drop()
                elif just_woke:
                    # Cut the phrase out by time. It's often transcribed as other words ("Hey jobys").
                    gate.arm(now)
                    ears.drop()
                elif entered:
                    gate.arm(now)
                elif cfg.voice_interrupt and ears.barge_in(mouth.speaking):
                    interrupt(now)

            endpointer = Endpointer(end_silence_ms=cfg.end_silence_ms)
            ears = Ears(
                vad.prob,
                endpointer,
                on_frame=on_frame,
                on_start=lambda: gate.utterance_started(loop.time(), mouth.speaking),
            )

            async def process_utterance(utt: np.ndarray, speech_end: float) -> None:
                nonlocal first_audio_ts, barge_in_flag
                first_audio_ts = None
                barge_in_flag = False

                t_stt = time.perf_counter()
                text = strip_wake(await asyncio.to_thread(stt.transcribe, utt))
                stt_ms = (time.perf_counter() - t_stt) * 1000
                _debug_line(debug, f"user={text!r}")

                if len(re.findall(r"\w", text)) < 2:
                    gate.arm(loop.time())  # only the wake phrase or a noise: keep waiting for the command
                    return

                await show("You", text)
                if phone:
                    await audio.state("thinking")
                first_sentence_ms: float | None = None
                spoken_parts: list[str] = []
                error_name: str | None = None

                def set_error(name: str) -> None:
                    nonlocal error_name
                    error_name = name

                async def sentences():
                    nonlocal first_sentence_ms
                    async for s in safe_sentences(handle(text, deps), on_error=set_error):
                        if first_sentence_ms is None:
                            first_sentence_ms = (time.perf_counter() - speech_end) * 1000
                        spoken_parts.append(s)
                        await show("Lumen", s)
                        yield s

                deps.frame_ms = None
                deps.last_route, deps.last_route_ms = "none", 0.0  # in case the turn is cut before routing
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
                    if deps.frame_ms is not None:  # opening the camera and getting one picture
                        row["frame_ms"] = round(deps.frame_ms, 1)
                    if error_name is not None:
                        row["error"] = error_name
                    append_jsonl(TURNS_LOG, row)
                    if phone:
                        await audio.state("listening")

                if deps.pending is not None:  # Lumen asked something, so listen without the wake word
                    await asyncio.sleep(0.25)  # let its own voice fade from the room
                    ears.drop()
                    gate.arm(loop.time(), 12.0)
                    deps.pending_until = time.monotonic() + 15.0  # the answer may end after the window opens

            async def speak_reminders() -> None:
                nonlocal turn_task
                while True:
                    for rid, _, what in memory.due(datetime.now()):
                        if turn_task is not None and not turn_task.done():
                            break  # never talk over a conversation; try again shortly
                        turn_task = asyncio.create_task(say_once(f"Reminder: {to_user(what)}."))
                        await asyncio.wait({turn_task})
                        if not turn_task.cancelled() and turn_task.exception() is None:
                            memory.done(rid)
                    await asyncio.sleep(5)

            reminder_task = asyncio.create_task(speak_reminders())
            for net in (finder.detector.net, finder.embedder.net):  # compile now, so the first search doesn't wait
                loop.run_in_executor(None, net.load)
            print("Listening (say wake word or press Enter, Ctrl+C to quit)...")
            if not TURNS_LOG.exists():  # nobody has talked to Lumen on this computer yet
                deps.last_route = "help"
                turn_task = asyncio.create_task(welcome())
            async for utt in ears.utterances(audio.frames()):
                # The user stopped talking before the end-of-speech silence, which counts as latency.
                speech_end = time.perf_counter() - endpointer.end_silence_s
                if not gate.should_process(loop.time()):
                    continue
                gate.turn_started()
                if turn_task is not None and not turn_task.done():
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                turn_task = asyncio.create_task(process_utterance(utt, speech_end))
        finally:
            for task in (reminder_task, web_task):
                if task is not None:
                    task.cancel()
            if memory is not None:
                memory.close()
            camera.close()
            await release_brain(client, prof["brain"])


def main() -> None:
    debug = "--debug" in sys.argv[1:]
    if "--unpair" in sys.argv[1:]:
        memory = Memory(MEMORY_DB, stored_key())
        memory.forget_devices()
        memory.close()
        print("All phones are unpaired.")
        return
    try:
        asyncio.run(run_loop(debug=debug, phone="--phone" in sys.argv[1:], pair="--pair" in sys.argv[1:]))
    except DeviceError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
