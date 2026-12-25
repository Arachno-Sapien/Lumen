"""Lumen's voice loop (`uv run python -m lumen`)."""

import os

# Must be set before numpy / onnxruntime / huggingface imports (docs/03, docs/05).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import asyncio
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
from typing import AsyncIterator, Callable
import warnings

import httpx
import numpy as np
import psutil

from lumen import desk as dashboard
from lumen.audio import Ears, Endpointer, Vad, WakeWord, default_wakeword_path, make_stt, vad_model_path
from lumen.bench import append_jsonl, vram_mb
from lumen.brain import brain_from_config
from lumen.config import Config, load, profile, version_at_least
from lumen.devices import Camera, DeviceError, LaptopAudio, enter_pressed, keep_loaded
from lumen.find import Detector, Embedder
from lumen.memory import Memory, announce, clear_history, stored_key, turn as memory_turn
from lumen.router import route
from lumen.safety import HAZARDS, asks_permission, guard
from lumen.speech import Mouth, piper_voice
from lumen.teach import Finder
from lumen.vision import READ_PROMPT, encode, look_prompt, problem

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
TURNS_LOG = ROOT / "data" / "logs" / "turns.jsonl"
DEBUG_LOG = ROOT / "data" / "logs" / "debug.log"
APP_LOG = ROOT / "data" / "logs" / "lumen.log"
MEMORY_DB = ROOT / "data" / "memory.db"
OLLAMA = "http://127.0.0.1:11434"
SORRY = "Sorry, something went wrong with that one."
# Spoken on the first run, and whenever someone asks "What can you do?".
WELCOME = (
    "Hello, I'm Lumen. To talk to me, say hey Lumen and then your question, or press Enter first.",
    "On the phone page, press the Talk button instead.",
    "Ask what's in front of you, or say read this, and I'll take one picture and tell you.",
    "I can find things, like: where is my phone?",
    "I can keep notes, timers and reminders: say remember that, set a timer, or remind me to.",
    "I don't keep your voice or your pictures.",
    "I make mistakes, so check medicine, money and traffic another way. I can't call for help in an emergency.",
    "To hear this again, ask: what can you do?",
)
# The speech library asks for a graphics card first, although Lumen runs it on the processor on purpose.
warnings.filterwarnings("ignore", message="Specified provider 'CUDAExecutionProvider'")
_WAKE_RX = re.compile(r"^\W*(?:hey|hi|hay)\W+jarvis\b\W*", re.I)


# "Hey Lumen" is found in the transcript. The recogniser spells it many ways ("Halo men", "Hey, lament", "Hey Lee Min"), so
# this compares the letters without spaces: a "hey" or "ha" sound, then l, a vowel, m, a vowel and n.
_HEY_LUMEN = re.compile(
    r"h[ae][iy]+l[aeiouyw]{1,3}(?:m(?:ea|[aei])|n[ie])n|hal[aeiouyw]{1,3}m(?:ea|[ei])n|hello?lu+m[aei]n|(?:hey?|hi|ok|okay|a|aid)lu+m[ei]n(?!i?um|a|o)|heyl[ae]m[eo]nt?")
_HALYMAN = re.compile(r"^\W*hal[aeiouyw]{1,3}\W?man\b\W*", re.I)  # but not "Halima needs", a real name
_LUMEN = re.compile(r"^\W*lumen(?=\W*[,.!?]|\W*$|\s+stop\b)\W*", re.I)  # by its name alone, only as a form of address


def after_hey_lumen(text: str) -> str | None:
    """What was said after "hey Lumen", or None if Lumen wasn't being spoken to. It may follow another sentence."""
    starts = [0, *(m.end() for m in re.finditer(r"[.?!]\s+", text))]
    return next((said for i in starts if (said := _addressed(text[i:])) is not None), None)


def _addressed(text: str) -> str | None:
    if m := _LUMEN.match(text) or _HALYMAN.match(text):
        return text[m.end() :]
    letters = [(i, c) for i, c in enumerate(text.lower()) if c.isalpha()]
    m = _HEY_LUMEN.match("".join(c for _, c in letters[:16]))
    if not m:
        return None
    rest = text[letters[m.end() - 1][0] + 1 :]
    return re.sub(r"^\w{0,2}\b\W*", "", rest) if rest[:1].isalpha() else rest.lstrip(" ,.!?-")


def strip_wake(text: str) -> str:
    """Drop a leading wake phrase so the router sees only the command."""
    text = _WAKE_RX.sub("", text)
    said = after_hey_lumen(text)
    return text if said is None else said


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

    @property
    def own_voice(self) -> bool:
        """True if what was just heard began while Lumen was speaking."""
        return self._echo

    def turn_started(self) -> None:
        self._armed_until = -1.0
        self._echo = False


def battery_words(battery) -> str:
    if battery is None:
        return "This computer has no battery."
    return f"The laptop's battery is at {round(battery.percent)} percent{' and plugged in' if battery.power_plugged else ''}."


def adjusted(action: str, sound: dict) -> tuple[str, int, str]:
    """Return (setting, new value, what to say) for "louder", "slower" and so on."""
    key, step, low, high = ("volume", 20, 20, 100) if action in ("louder", "quieter") else ("speed", 15, 70, 145)
    old = sound[key]
    new = min(high, max(low, old + (step if action in ("louder", "faster") else -step)))
    if new == old:
        return key, old, {"louder": "That's as loud as I go. You can turn up the laptop's own volume.", "quieter": "That's as quiet as I go.",
                          "faster": "That's as fast as I go.", "slower": "That's as slow as I go."}[action]
    return key, new, {"louder": "Is this better?", "quieter": "Is this better?", "faster": "I'll speak faster.", "slower": "I'll speak more slowly."}[action]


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
    if r.action == "cannot":
        yield r.arg
        return
    if r.action == "repeat":
        for sentence in deps.last_reply or ["There's nothing to repeat."]:
            yield sentence
        return
    if r.action == "battery":
        yield battery_words(psutil.sensors_battery())
        return
    if r.action in ("louder", "quieter", "faster", "slower"):
        yield await deps.tune(*adjusted(r.action, deps.sound()))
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
    if r.action in ("remember", "recall", "list_facts", "forget", "remind", "list_reminders", "timer", "alarm", "time_left", "cancel", "read_list"):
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


async def run_loop(debug: bool = False, phone: bool = False, pair: bool = False, desk=None) -> None:
    """Listen and answer until cancelled. With a desk (lumen/desk.py), the dashboard shows and controls everything."""
    if debug:
        print(f"WARNING: --debug enabled; transcripts will be written to {DEBUG_LOG}")

    cfg = load(ROOT / "config.toml")
    prof = profile(cfg)
    threads = prof["threads"]

    camera = Camera()
    memory = reminder_task = web_task = ollama = None
    pages: list = []  # everything with a screen: the phone page and the dashboard

    async def show(who: str, text: str) -> None:
        for page in pages:
            await page.show(who, text)

    async def state(value: str) -> None:
        for page in pages:
            await page.state(value)

    async with httpx.AsyncClient(base_url=OLLAMA, timeout=60.0) as client:
        try:
            if desk:
                await desk.state("starting", "Starting the language model")
                if await dashboard.ollama_state(client, prof["brain"]) == "stopped":
                    ollama = dashboard.start_ollama()
                    for _ in range(40):
                        if await dashboard.ollama_state(client, prof["brain"]) != "stopped":
                            break
                        await asyncio.sleep(0.5)
            await _check_ollama(client, cfg, prof)
            if desk:
                await desk.state("starting", "Loading speech and hearing")

            vad = Vad(vad_model_path(), threads=threads["vad"])
            stt = make_stt(cfg.language, MODELS, prof)
            wake = WakeWord(default_wakeword_path()) if cfg.wake_word else None
            synth, tts_rate = piper_voice(MODELS, cfg.voice or prof["tts"], threads=threads["tts"], speed=cfg.speed)
            memory = Memory(MEMORY_DB, stored_key())
            audio, pressed = LaptopAudio(), enter_pressed
            mobile = None
            if phone or desk:
                from lumen import server

                mobile = server.Phone()
                mobile.online = cfg.api_model if cfg.provider == "openai" else ""
                pages.append(mobile)
                audio = camera = mobile
                if desk:
                    audio = camera = dashboard.Either(LaptopAudio(), Camera(), mobile, desk, cfg.camera_faces_user)
                    pages.append(desk)
                pressed = audio.pressed
                pairing = server.Pairing(memory)
                address = cfg.phone_url or await asyncio.to_thread(server.tailscale_url)
                allowed = server.origins_for(address)
                web_task = asyncio.create_task(server.serve(server.build(mobile, pairing, allowed), server.PORT))
                if desk:
                    pass  # it has its own pairing page
                elif pair or not memory.devices():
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
                if desk:
                    await desk.state("speaking")
                await audio.play(pcm if cfg.volume == 100 else (pcm * (cfg.volume / 100)).astype(np.int16), tts_rate)

            mouth = Mouth(synth, play_and_mark)

            async def say_once(*sentences: str) -> None:
                async def each():
                    for s in sentences:
                        if s != "Ready.":
                            await show("Lumen", s)
                        yield s

                try:
                    await mouth.speak(each())
                finally:
                    await state("listening")

            async def welcome() -> None:
                if phone:
                    await mobile.here.wait()  # nobody hears it before the page is open
                await say_once(*WELCOME)

            await say_once("Ready.")

            async def tune(key: str, value, words: str = "") -> str:
                """Change a setting now and keep it for next time."""
                nonlocal cfg, wake, tts_rate
                if value != getattr(cfg, key):
                    dashboard.change_setting(cfg, key, value)
                    cfg = finder.cfg = replace(cfg, **{key: value})
                    if key in ("voice", "speed"):
                        mouth.synth, tts_rate = await asyncio.to_thread(piper_voice, MODELS, cfg.voice or prof["tts"], threads["tts"], cfg.speed)
                    elif key == "wake_word":
                        dashboard.change_setting(cfg, "hey_lumen", cfg.hey_lumen)  # left out, it would follow wake_word at the next start
                        wake = await asyncio.to_thread(WakeWord, default_wakeword_path()) if value else None
                    elif key == "end_silence_ms":
                        endpointer.set_silence(value)
                return words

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
                last_reply=[],
                tune=tune,
                sound=lambda: {"volume": cfg.volume, "speed": cfg.speed},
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
                    ears.drop(0 if entered else ears.AFTER_WAKE)  # before a key press there is only Lumen's own voice
                elif just_woke:
                    # Cut the phrase out by time. It's often transcribed as other words ("Hey jobys").
                    gate.arm(now)
                    ears.drop(ears.AFTER_WAKE)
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
                t_stt = time.perf_counter()
                text = strip_wake(await asyncio.to_thread(stt.transcribe, utt))
                stt_ms = (time.perf_counter() - t_stt) * 1000
                if len(re.findall(r"\w", text)) < 2:
                    gate.arm(loop.time())  # only the wake phrase or a noise: keep waiting for the command
                    return
                await answer(text, speech_end, stt_ms)

            async def answer(text: str, speech_end: float, stt_ms: float | None = None) -> None:
                """Reply to one request. Without stt_ms it was typed, not spoken."""
                nonlocal first_audio_ts, barge_in_flag
                first_audio_ts = None
                barge_in_flag = False
                _debug_line(debug, f"user={text!r}")
                await show("You", text)
                await state("thinking")
                first_sentence_ms: float | None = None
                spoken_parts: list[str] = []
                before = deps.last_reply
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
                    # If something was forgotten meanwhile, last_reply was emptied, and this reply may contain it.
                    if spoken_parts and deps.last_route != "repeat" and deps.last_reply is before:
                        deps.last_reply = spoken_parts
                    first_audio_ms = (
                        (first_audio_ts - speech_end) * 1000 if first_audio_ts is not None else None
                    )
                    row = {
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        **({"stt_ms": round(stt_ms, 1)} if stt_ms is not None else {"typed": True}),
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
                    await state("listening")

                if deps.pending is not None:  # Lumen asked something, so listen without the wake word
                    await asyncio.sleep(0.25)  # let its own voice fade from the room
                    ears.drop()
                    gate.arm(loop.time(), 12.0)
                    deps.pending_until = time.monotonic() + 15.0  # the answer may end after the window opens

            async def begin(coro) -> None:
                """Start answering, dropping whatever Lumen was still doing."""
                nonlocal turn_task
                gate.turn_started()
                if turn_task is not None and not turn_task.done():
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                turn_task = asyncio.create_task(coro)

            async def speak_reminders() -> None:
                nonlocal turn_task
                while True:
                    for rid, _, what in memory.due(datetime.now()):
                        if turn_task is not None and not turn_task.done():
                            break  # never talk over a conversation; try again shortly
                        turn_task = asyncio.create_task(say_once(*announce(what, datetime.now())))
                        await asyncio.wait({turn_task})
                        if not turn_task.cancelled() and turn_task.exception() is None:
                            memory.done(rid)
                    coming = [(due - datetime.now()).total_seconds() for _, due, _ in memory.reminders()[:1]]
                    await asyncio.sleep(min([5.0, *(max(0.2, s) for s in coming)]))  # a timer should end on time

            def buttons() -> dict:
                """Everything the dashboard can ask for. Each returns a problem to show, or None."""

                async def ask(m) -> None:
                    text = m["text"].strip()[:500]
                    if text:
                        if mouth.speaking:
                            interrupt(loop.time())
                        await begin(answer(text, time.perf_counter()))

                async def talk(_) -> None:
                    desk.press()

                async def stop(_) -> None:
                    if turn_task is not None and not turn_task.done():
                        interrupt(loop.time())
                        gate.turn_started()  # stop only; don't wait for a command

                async def mic(m) -> None:
                    desk.muted, desk.mic_problem = m["on"] is not True, ""

                async def camera_off(_) -> None:
                    camera.close()

                async def add_note(m) -> str | None:
                    text = m["text"].strip()[:500]
                    if not text:
                        return "Write the note first."
                    memory.add_fact(text, datetime.now())

                async def delete_note(m) -> None:
                    memory.forget(int(m["id"]))
                    clear_history(deps)

                async def add_reminder(m) -> str | None:
                    due, text = dashboard.reminder_from(m, datetime.now())
                    if due <= datetime.now():
                        return "That time has already passed. Pick a later one."
                    memory.add_reminder(due, text)

                async def delete_reminder(m) -> None:
                    memory.done(int(m["id"]))
                    deps.last_reply = []

                async def delete_object(m) -> None:
                    memory.forget_object(str(m["name"]))

                async def wipe(_) -> None:
                    memory.wipe()
                    clear_history(deps)

                async def change(m) -> None:
                    key, value = m["key"], m["value"]
                    if key not in dashboard.SETTINGS:
                        raise ValueError(key)
                    await tune(key, value)
                    if key in ("voice", "volume", "speed"):
                        await begin(say_once("This is how I sound now."))

                async def pair_phone(_) -> str | None:
                    if not address:
                        return "Set up Tailscale first."
                    import segno

                    link = f"{address.rstrip('/')}/#{pairing.new_token()}"
                    await desk.send("pairing", qr=segno.make(link).svg_data_uri(scale=6, border=3, dark="#10202f", light="#ffffff"),
                                    link=link, seconds=server.TOKEN_SECONDS)

                async def unpair(_) -> None:
                    memory.forget_devices()

                async def tailscale(_) -> str | None:
                    nonlocal address
                    text, link = await dashboard.tailscale_serve()
                    if link:
                        await desk.send("link", text=text, url=link)
                        return None
                    address = await asyncio.to_thread(server.tailscale_url)
                    allowed.update(server.origins_for(address))
                    return text or None

                async def ollama_start(_) -> str | None:
                    nonlocal ollama
                    if await dashboard.ollama_state(client, prof["brain"]) == "stopped":
                        ollama = dashboard.start_ollama()
                        if ollama is None:
                            return "Ollama isn't installed. Get it from ollama.com, then try again."

                return {"ask": ask, "talk": talk, "stop": stop, "mic": mic, "camera_off": camera_off, "add_note": add_note,
                        "delete_note": delete_note, "add_reminder": add_reminder, "delete_reminder": delete_reminder,
                        "delete_object": delete_object, "wipe": wipe, "set": change, "pair": pair_phone, "unpair": unpair,
                        "tailscale": tailscale, "start_ollama": ollama_start}

            async def dashboard_status() -> dict:
                return {
                    "notes": [{"id": i, "text": t, "at": at} for i, t, at in memory.notes()],
                    "reminders": [{"id": i, "text": t, "at": due.isoformat()} for i, due, t in memory.reminders()],
                    "objects": memory.objects(),
                    "phone": {"address": address, "connected": mobile.connected, "paired": len(memory.devices())},
                    "settings": {k: getattr(cfg, k) for k in dashboard.SETTINGS} | {"voice": cfg.voice or prof["tts"]},
                    "online": mobile.online,
                    "ollama": await dashboard.ollama_state(client, prof["brain"]),
                    "health": await asyncio.to_thread(dashboard.health, TURNS_LOG),
                }

            reminder_task = asyncio.create_task(speak_reminders())
            for net in (finder.detector.net, finder.embedder.net):  # compile now, so the first search doesn't wait
                loop.run_in_executor(None, net.load)
            if desk:
                desk.do, desk.status, desk.busy = buttons(), dashboard_status, lambda: mobile.connected
            await state("listening")
            print("Listening (say wake word or press Enter, Ctrl+C to quit)...")
            if not TURNS_LOG.exists():  # nobody has talked to Lumen on this computer yet
                deps.last_route = "help"
                turn_task = asyncio.create_task(welcome())
            async for utt in ears.utterances(audio.frames()):
                # The user stopped talking before the end-of-speech silence, which counts as latency.
                speech_end = time.perf_counter() - endpointer.end_silence_s
                if not gate.should_process(loop.time()):
                    if cfg.hey_lumen and not deps.paused and not gate.own_voice:
                        t_stt = time.perf_counter()
                        said = after_hey_lumen(await asyncio.to_thread(stt.transcribe, utt))  # anything else is dropped here, unlogged
                        if said is not None and len(re.findall(r"\w", said)) < 2:
                            gate.arm(loop.time())
                        elif said is not None:
                            await begin(answer(said, speech_end, (time.perf_counter() - t_stt) * 1000))
                    continue
                await begin(process_utterance(utt, speech_end))
        finally:
            for task in (reminder_task, web_task):
                if task is not None:
                    task.cancel()
            if memory is not None:
                memory.close()
            camera.close()
            await release_brain(client, prof["brain"])
            if ollama is not None:  # only the copy Lumen started itself
                ollama.terminate()


async def run_app(debug: bool = False) -> None:
    """Run Lumen behind its dashboard window until the window is closed."""
    from lumen import server

    if not dashboard.port_free(dashboard.PORT):  # already running, so only show the window again
        if dashboard.ours(dashboard.PORT):
            dashboard.open_window(dashboard.current_token())
        else:
            dashboard.alert(f"Another user's program is using port {dashboard.PORT}, so Lumen can't open its window.")
        return
    token = dashboard.new_token()
    desk = dashboard.Desk(token)
    web = asyncio.create_task(server.serve(desk.app(), dashboard.PORT))
    for _ in range(100):  # the secret goes into the window's address, so first be sure that this program answers there
        if await asyncio.to_thread(dashboard.ours, dashboard.PORT):
            break
        await asyncio.sleep(0.1)
    else:
        web.cancel()
        dashboard.alert("Lumen couldn't open its window. Restart the computer and try again.")
        return
    watch = asyncio.create_task(desk.watch())
    dashboard.open_window(token)
    try:
        if not dashboard.port_free(server.PORT):
            await desk.state("failed", "Another copy of Lumen is running in a terminal. Close it, then open Lumen again.")
            await desk.quit.wait()
            return
        voice = asyncio.create_task(run_loop(debug=debug, desk=desk))
        leaving = asyncio.create_task(desk.quit.wait())
        await asyncio.wait({voice, leaving}, return_when=asyncio.FIRST_COMPLETED)
        if voice.done() and voice.exception() is not None:
            print(f"Lumen stopped: {voice.exception()!r}", file=sys.stderr)
            await desk.state("failed", f"Lumen couldn't start. {voice.exception()}")
            await desk.quit.wait()
        voice.cancel()
        await asyncio.gather(voice, return_exceptions=True)
    finally:
        await desk.goodbye()
        await asyncio.sleep(0.3)
        watch.cancel()
        web.cancel()
        await asyncio.gather(watch, web, return_exceptions=True)


def main() -> None:
    debug = "--debug" in sys.argv[1:]
    if "--app" in sys.argv[1:]:
        if sys.stdout is None:  # started from its icon, without a terminal
            APP_LOG.parent.mkdir(parents=True, exist_ok=True)
            sys.stdout = sys.stderr = APP_LOG.open("w", encoding="utf-8", buffering=1)
        try:
            asyncio.run(run_app(debug))
        except KeyboardInterrupt:
            print("\nStopped.")
        return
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
