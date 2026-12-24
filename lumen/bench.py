"""Phase 0 benchmark: each model alone, on fixed inputs, on this machine.

    uv run python -m lumen.bench            # voice + vision + llm
    uv run python -m lumen.bench voice      # or: voice-alt, vision, llm
Each result prints as one JSON line and is appended to data/logs/bench.jsonl.
"""
import os

# Before numpy/onnx imports: stop stray OpenMP/MKL thread pools (docs/03 thread budget).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import base64
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from lumen.brain import SYSTEM

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
LOG = ROOT / "data" / "logs" / "bench.jsonl"
OLLAMA = "http://127.0.0.1:11434"
BRAINS = ["qwen3-vl:2b-instruct-q4_K_M", "qwen3-vl:4b-instruct-q4_K_M"]

COMMANDS = [
    "Hey, what time is my doctor's appointment tomorrow?",
    "Can you read the label on this bottle for me?",
    "Where did I leave my keys?",
    "Remind me to take my tablets at nine tonight.",
]

TOOLS = [
    {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {arg: {"type": "string"}} if arg else {}, "required": [arg] if arg else []}}}
    for name, desc, arg in [
        ("look", "Look through the camera and answer a question about what is visible.", "question"),
        ("read_text", "Read the text visible to the camera, such as a label, sign or letter.", None),
        ("find_object", "Find a named object in view and say where it is.", "name"),
        ("remember", "Store a fact the user wants remembered.", "text"),
    ]
]

TOOL_CASES = [
    ("Where did I leave my keys?", "find_object"),
    ("What am I holding right now?", "look"),
    ("Remember that my locker code is 4512.", "remember"),
    ("Read the label on this bottle for me.", "read_text"),
    ("Tell me a short joke about cats.", None),
    ("Is there a cup on the table in front of me?", "look"),
]


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def stats(xs: list[float]) -> dict:
    xs = sorted(xs)
    # ponytail: nearest-rank p95; with n<20 it is effectively the max, which is the honest reading.
    return {"n": len(xs), "p50": round(xs[len(xs) // 2], 1), "p95": round(xs[min(len(xs) - 1, int(len(xs) * 0.95))], 1)}


def rss_mb() -> int:
    return round(psutil.Process().memory_info().rss / 2**20)


def vram_mb() -> int:
    import pynvml

    pynvml.nvmlInit()
    return round(pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 2**20)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def record(name: str, **fields) -> None:
    row = {"bench": name, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
    print(json.dumps(row), flush=True)
    append_jsonl(LOG, row)


def wer(ref: str, hyp: str) -> float:
    r, h = (re.findall(r"[a-z0-9']+", s.lower()) for s in (ref, hyp))
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[-1] / max(len(r), 1)


_SAME = {"colour": "color", "to-day": "today", "two thousand": "2000", "three": "3", "ten": "10", "twenty": "20"}


def spoken(text: str) -> str:
    """Fold spellings that sound the same, so '20' for 'twenty' isn't counted as a hearing error."""
    # ponytail: covers the words in scripts/record_testset.py; use a full number normaliser for free text.
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    for a, b in _SAME.items():
        text = re.sub(rf"\b{a}\b", b, text)
    return text


def ort_opts(threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return so


# ---------------------------------------------------------------- voice

def bench_voice() -> None:
    import faster_whisper
    import onnxruntime as ort
    from faster_whisper import WhisperModel
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    cpu = ["CPUExecutionProvider"]

    # TTS
    r0, t0 = rss_mb(), time.perf_counter()
    sess = ort.InferenceSession(str(MODELS / "kokoro-v1.0.int8.onnx"), ort_opts(3), providers=cpu)
    tts = Kokoro.from_session(sess, str(MODELS / "voices-v1.0.bin"))
    load = ms(t0)
    tts.create("Ready.", voice="af_heart")
    first = []
    for _ in range(10):
        t0 = time.perf_counter()
        tts.create("Sure, here is what I can see.", voice="af_heart")
        first.append(ms(t0))
    t0 = time.perf_counter()
    audio, sr = tts.create(" ".join(COMMANDS), voice="af_heart")
    rtf = ms(t0) / 1000 / (len(audio) / sr)
    record("tts.kokoro-int8", threads=3, load_ms=round(load), first_sentence_ms=stats(first),
           rtf=round(rtf, 3), rss_delta_mb=rss_mb() - r0)

    # STT fixtures: Kokoro speech, 24 kHz -> 16 kHz. Clean synthetic speech, so WER here is optimistic.
    clips = []
    for text in COMMANDS:
        a, _ = tts.create(text, voice="am_michael")
        clips.append((text, resample_poly(a, 2, 3).astype(np.float32)))
    del tts, sess

    for size in ("small", "base"):
        r0, t0 = rss_mb(), time.perf_counter()
        model = WhisperModel(str(MODELS / f"whisper-{size}"), device="cpu", compute_type="int8",
                             cpu_threads=4, num_workers=1)
        load = ms(t0)

        def run(a, m=model):
            segs, _ = m.transcribe(a, language="en", beam_size=1, vad_filter=False,
                                   condition_on_previous_text=False, without_timestamps=True)
            return " ".join(s.text for s in segs)

        run(clips[0][1])
        times, errs = [], []
        for _ in range(3):
            for text, a in clips:
                t0 = time.perf_counter()
                hyp = run(a)
                times.append(ms(t0))
                errs.append(wer(text, hyp))
        record(f"stt.whisper-{size}-int8", threads=4, load_ms=round(load),
               clip_s=round(statistics.mean(len(a) / 16000 for _, a in clips), 2),
               ms=stats(times), wer=round(statistics.mean(errs), 3), rss_delta_mb=rss_mb() - r0)
        del model

    # VAD: Silero v6 as shipped with faster-whisper. 512 new samples + 64 context = 576 per 32 ms frame.
    vad = ort.InferenceSession(str(Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"),
                               ort_opts(1), providers=cpu)
    h = c = np.zeros((1, 1, 128), np.float32)
    frame = (np.random.default_rng(0).standard_normal((1, 576)) * 0.01).astype(np.float32)
    times = []
    for _ in range(500):
        t0 = time.perf_counter()
        _, h, c = vad.run(None, {"input": frame, "h": h, "c": c})
        times.append(ms(t0))
    s = stats(times)
    record("vad.silero-v6", threads=1, frame_ms=32, ms=s, one_core_pct=round(s["p50"] / 32 * 100, 2))

    # Wake word: openWakeWord with its bundled "hey jarvis" model (stand-in for a custom phrase).
    import openwakeword
    from openwakeword.model import Model

    ww = Model(wakeword_model_paths=[str(Path(openwakeword.__file__).parent / "resources" / "models" / "hey_jarvis_v0.1.onnx")])
    pcm = (np.random.default_rng(1).standard_normal(1280) * 300).astype(np.int16)
    for _ in range(20):
        ww.predict(pcm)
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        ww.predict(pcm)
        times.append(ms(t0))
    s = stats(times)
    record("wakeword.oww-0.4", frame_ms=80, ms=s, one_core_pct=round(s["p50"] / 80 * 100, 2))

    # Idle cost in real time: feed frames at their real rate and read this process's CPU use.
    for label, use_ww in (("vad-only", False), ("vad+wakeword", True)):
        proc = psutil.Process()
        proc.cpu_percent()
        end, n = time.perf_counter() + 15, 0
        while time.perf_counter() < end:
            t0 = time.perf_counter()
            _, h, c = vad.run(None, {"input": frame, "h": h, "c": c})
            n += 1
            if use_ww and n % 5 in (0, 3):  # one 80 ms wake-word frame per 2.5 VAD frames of 32 ms
                ww.predict(pcm)
            time.sleep(max(0.0, 0.032 - (time.perf_counter() - t0)))
        record(f"idle.{label}", seconds=15, cpu_total_pct=round(proc.cpu_percent() / psutil.cpu_count(), 2))


def bench_voice_alt() -> None:
    """Candidates that may replace Whisper (fixed 30 s encoder window) and Kokoro int8 (~500 ms floor)."""
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    cpu = ["CPUExecutionProvider"]

    def reopen(sess, threads):  # rebuild a library-made session under our thread budget
        return ort.InferenceSession(sess._model_path, ort_opts(threads), providers=cpu)

    def tts_case(name, synth, sr_of):
        synth("Ready.")
        first = []
        for _ in range(10):
            t0 = time.perf_counter()
            synth("Sure, here is what I can see.")
            first.append(ms(t0))
        short = []
        for _ in range(10):
            t0 = time.perf_counter()
            synth("Sure.")
            short.append(ms(t0))
        t0 = time.perf_counter()
        audio = synth(" ".join(COMMANDS))
        record(name, threads=3, first_sentence_ms=stats(first), one_word_ms=stats(short),
               rtf=round(ms(t0) / 1000 / (len(audio) / sr_of), 3))

    kok = Kokoro.from_session(ort.InferenceSession(str(MODELS / "kokoro-v1.0.onnx"), ort_opts(3), providers=cpu),
                              str(MODELS / "voices-v1.0.bin"))
    tts_case("tts.kokoro-fp32", lambda s: kok.create(s, voice="af_heart")[0], 24000)

    from piper import PiperVoice

    voice = PiperVoice.load(str(MODELS / "en_US-lessac-medium.onnx"))
    voice.session = reopen(voice.session, 3)
    tts_case("tts.piper-lessac-medium", lambda s: np.concatenate([c.audio_int16_array for c in voice.synthesize(s)]),
             voice.config.sample_rate)

    clips = []
    for text in COMMANDS:
        a, _ = kok.create(text, voice="am_michael")
        clips.append((text, resample_poly(a, 2, 3).astype(np.float32)))

    import moonshine_onnx

    tok = moonshine_onnx.load_tokenizer()
    for size in ("tiny", "base"):
        r0, t0 = rss_mb(), time.perf_counter()
        m = moonshine_onnx.MoonshineOnnxModel(model_name=f"moonshine/{size}")
        m.encoder, m.decoder = reopen(m.encoder, 4), reopen(m.decoder, 4)
        load = ms(t0)

        def run(a, m=m):
            return tok.decode_batch(m.generate(a[None, :]))[0]

        run(clips[0][1])
        times, errs = [], []
        for _ in range(3):
            for text, a in clips:
                t0 = time.perf_counter()
                hyp = run(a)
                times.append(ms(t0))
                errs.append(wer(text, hyp))
        record(f"stt.moonshine-{size}", threads=4, load_ms=round(load), ms=stats(times),
               wer=round(statistics.mean(errs), 3), rss_delta_mb=rss_mb() - r0)


# ---------------------------------------------------------------- vision

def bench_vision() -> None:
    import openvino as ov

    core = ov.Core()
    cases = [
        ("detector.rfdetr-nano", MODELS / "rfdetr-nano" / "rfdetr-nano.onnx", None),
        ("embed.dinov2-small-x16", MODELS / "dinov2-small.onnx", [16, 3, 224, 224]),
    ]
    for name, path, shape in cases:
        if not path.exists():
            print(f"skip {name}: run `uv run --group export python scripts/export_vision.py` first")
            continue
        for device, cfg in (("CPU", {"INFERENCE_NUM_THREADS": 2}), ("GPU.0", {})):
            model = core.read_model(path)
            if shape:
                model.reshape(shape)
            shp = [d.get_length() for d in model.inputs[0].get_partial_shape()]
            x = np.random.default_rng(0).random(shp, dtype=np.float32)
            cache = MODELS / "ov-cache"
            row = {"input": shp}
            for attempt in ("compile_cold_ms", "compile_cached_ms"):
                core.set_property({"CACHE_DIR": str(cache)})
                t0 = time.perf_counter()
                compiled = core.compile_model(model, device, cfg)
                row[attempt] = round(ms(t0))
            req = compiled.create_infer_request()
            for _ in range(5):
                req.infer({0: x})
            times = []
            for _ in range(30):
                t0 = time.perf_counter()
                req.infer({0: x})
                times.append(ms(t0))
            record(f"{name}.{device}", **row, ms=stats(times), rss_mb=rss_mb())


# ---------------------------------------------------------------- llm

def ollama_rss_mb() -> int:
    total = 0
    for p in psutil.process_iter(["name"]):
        if p.info["name"] and p.info["name"].lower() == "ollama.exe":
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
    return round(total / 2**20)


def chat(client, model: str, messages: list, tools=None) -> dict:
    body = {"model": model, "messages": messages, "stream": True, "keep_alive": -1,
            "options": {"num_ctx": 4096, "num_predict": 200, "temperature": 0.3}}
    if tools:
        body["tools"] = tools
    t0 = time.perf_counter()
    first = sentence = None
    text, calls, final = "", [], {}
    with client.stream("POST", f"{OLLAMA}/api/chat", json=body, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            ev = json.loads(line)
            msg = ev.get("message", {})
            if msg.get("content"):
                first = first or ms(t0)
                text += msg["content"]
                if sentence is None and len(text) > 20 and re.search(r"[.!?](\s|$)", text[20:]):
                    sentence = ms(t0)
            calls += msg.get("tool_calls") or []
            if ev.get("done"):
                final = ev
    total = ms(t0)
    return {"first": first or total, "sentence": sentence or total, "total": total,
            "text": text, "calls": calls, "final": final}


def bench_llm() -> None:
    import cv2
    import httpx

    client = httpx.Client()
    try:
        have = {m["name"] for m in client.get(f"{OLLAMA}/api/tags").json()["models"]}
    except httpx.HTTPError as e:
        print(f"skip llm: Ollama not reachable ({e})")
        return
    img = cv2.imread(str(MODELS / "coco-000000039769.jpg"))

    for model in BRAINS:
        if model not in have:
            print(f"skip {model}: not pulled")
            continue
        for m in client.get(f"{OLLAMA}/api/ps").json().get("models", []):
            client.post(f"{OLLAMA}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
        time.sleep(2)
        base_vram = vram_mb()
        t0 = time.perf_counter()
        client.post(f"{OLLAMA}/api/generate", json={"model": model, "prompt": "", "keep_alive": -1,
                                                    "options": {"num_ctx": 4096}}, timeout=300)
        load = ms(t0)
        ps = next(m for m in client.get(f"{OLLAMA}/api/ps").json()["models"] if m["name"] == model)
        record(f"llm.load.{model}", load_ms=round(load), size_mb=round(ps["size"] / 2**20),
               gpu_pct=round(100 * ps["size_vram"] / ps["size"]), vram_used_mb=vram_mb() - base_vram,
               ollama_rss_mb=ollama_rss_mb())

        # Text turn. Run 1 pays for the system prompt; later runs should reuse the cached prefix.
        runs = []
        for _ in range(6):
            runs.append(chat(client, model, [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": "What's one quick tip for staying focused while studying?"}]))
        warm = runs[1:]
        f = warm[-1]["final"]
        record(f"llm.text.{model}", cold_first_token_ms=round(runs[0]["first"]),
               first_token_ms=stats([r["first"] for r in warm]), first_sentence_ms=stats([r["sentence"] for r in warm]),
               total_ms=stats([r["total"] for r in warm]), prompt_tokens=f.get("prompt_eval_count"),
               gen_tok_s=round(f["eval_count"] / (f["eval_duration"] / 1e9), 1), sample=warm[-1]["text"][:160])

        # Vision turn at three image sizes.
        for side in (512, 768, 1024):
            hgt, wid = img.shape[:2]
            k = side / max(hgt, wid)
            jpg = cv2.imencode(".jpg", cv2.resize(img, (round(wid * k), round(hgt * k)), interpolation=cv2.INTER_AREA),
                               [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
            b64 = base64.b64encode(jpg.tobytes()).decode()
            runs = [chat(client, model, [{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": "What's in front of me?", "images": [b64]}])
                    for _ in range(3)]
            f = runs[-1]["final"]
            record(f"llm.vision{side}.{model}", jpeg_kb=round(len(jpg) / 1024), prompt_tokens=f.get("prompt_eval_count"),
                   prefill_ms=round(f.get("prompt_eval_duration", 0) / 1e6), first_sentence_ms=stats([r["sentence"] for r in runs]),
                   total_ms=stats([r["total"] for r in runs]), vram_mb=vram_mb(), sample=runs[-1]["text"][:160])

        # Tool choice: does the model pick the right tool (or none)?
        right, times = 0, []
        for prompt, want in TOOL_CASES:
            r = chat(client, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], tools=TOOLS)
            got = r["calls"][0]["function"]["name"] if r["calls"] else None
            right += got == want
            times.append(r["total"])
            print(f"  tool case: {prompt!r} want={want} got={got}")
        record(f"llm.tools.{model}", correct=right, cases=len(TOOL_CASES), total_ms=stats(times))

        client.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


def bench_llm_api() -> None:
    import asyncio
    import httpx
    from lumen.brain import brain_from_config
    from lumen.config import load

    cfg = load(ROOT / "config.toml")
    if cfg.provider != "openai":
        print("skip llm-api: provider != 'openai' in config.toml")
        return

    async def run_turns():
        async with httpx.AsyncClient(base_url=OLLAMA, timeout=60) as client:
            brain = brain_from_config(cfg, client)
            first_sentences, usages = [], []
            for _ in range(6):
                t0 = time.perf_counter()
                first_ms = None
                async for _ in brain.reply("What's one quick tip for staying focused while studying?"):
                    if first_ms is None:
                        first_ms = ms(t0)
                first_sentences.append(first_ms or ms(t0))
                if brain.last_usage:
                    usages.append(brain.last_usage)
            return first_sentences, usages

    first_sentences, usages = asyncio.run(run_turns())
    record(
        f"llm.api.{cfg.api_model}",
        first_sentence_ms=stats(first_sentences),
        last_usage=usages[-1] if usages else None,
    )


def bench_turns() -> None:
    path = ROOT / "data" / "logs" / "turns.jsonl"
    if not path.exists():
        print("no turns log yet:", path)
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    vals = [float(r["first_audio_ms"]) for r in rows if r.get("first_audio_ms") is not None]
    if not vals:
        print("no first_audio_ms entries in", path)
        return
    s = stats(vals)
    barge_ins = sum(1 for r in rows if r.get("barge_in"))
    print(json.dumps({"turns": len(rows), "barge_ins": barge_ins, "first_audio_ms": s}))


def app_hears(pcm: np.ndarray) -> np.ndarray:
    """Cut a recording to the speech the app would transcribe: same VAD, endpointer and pre-roll."""
    import asyncio
    from lumen.audio import Ears, Endpointer, Vad, vad_model_path

    async def frames():
        x = np.pad(pcm, (0, -len(pcm) % 512 + 512 * 12))  # quiet tail, so the last utterance ends
        for block in x.reshape(-1, 512):
            yield block

    async def go():
        return [u async for u in Ears(Vad(vad_model_path()).prob, Endpointer()).utterances(frames())]

    parts = asyncio.run(go())
    return np.concatenate(parts) if parts else np.zeros(512, dtype=np.float32)


def bench_voice_real() -> None:
    import wave
    from faster_whisper import WhisperModel
    from lumen.audio import Stt

    voice_dir = ROOT / "data" / "testsets" / "voice"
    prompts_file = voice_dir / "prompts.txt"
    if not prompts_file.exists():
        print(f"skip voice-real: missing {prompts_file}. Run `uv run python scripts/record_testset.py` first.")
        return

    prompts = [line.strip() for line in prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    clips: list[tuple[str, np.ndarray]] = []
    for idx, text in enumerate(prompts):
        wav_path = voice_dir / f"{idx:03d}.wav"
        if not wav_path.exists():
            continue
        with wave.open(str(wav_path), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        clips.append((text, app_hears(pcm)))

    if not clips:
        print(f"skip voice-real: no WAV files in {voice_dir}. Run `uv run python scripts/record_testset.py` first.")
        return

    moon = Stt(MODELS / "moonshine-base", threads=4)
    moon.transcribe(clips[0][1])
    m_times, m_errs, m_norm = [], [], []
    for text, audio in clips:
        t0 = time.perf_counter()
        hyp = moon.transcribe(audio)
        m_times.append(ms(t0))
        m_errs.append(wer(text, hyp))
        m_norm.append(wer(spoken(text), spoken(hyp)))
    record("stt.real.moonshine-base", n=len(clips), ms=stats(m_times), wer=round(statistics.mean(m_errs), 3),
           wer_norm=round(statistics.mean(m_norm), 3))
    del moon

    whisp = WhisperModel(str(MODELS / "whisper-base"), device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
    whisp.transcribe(clips[0][1], language="en", beam_size=1, vad_filter=False,
                     condition_on_previous_text=False, without_timestamps=True)
    w_times, w_errs, w_norm = [], [], []
    for text, audio in clips:
        t0 = time.perf_counter()
        segs, _ = whisp.transcribe(audio, language="en", beam_size=1, vad_filter=False,
                                   condition_on_previous_text=False, without_timestamps=True)
        hyp = " ".join(s.text for s in segs)
        w_times.append(ms(t0))
        w_errs.append(wer(text, hyp))
        w_norm.append(wer(spoken(text), spoken(hyp)))
    record("stt.real.whisper-base-int8", n=len(clips), ms=stats(w_times), wer=round(statistics.mean(w_errs), 3),
           wer_norm=round(statistics.mean(w_norm), 3))


if __name__ == "__main__":
    which = sys.argv[1:] or ["voice", "vision", "llm"]
    if which == ["turns"]:
        bench_turns()
        sys.exit(0)
    record("machine", cpu=psutil.cpu_count(logical=False), threads=psutil.cpu_count(),
           ram_gb=round(psutil.virtual_memory().total / 2**30, 1), ram_free_gb=round(psutil.virtual_memory().available / 2**30, 1),
           vram_used_mb=vram_mb(), on_ac=bool(getattr(psutil.sensors_battery(), "power_plugged", True)))
    for name in which:
        {
            "voice": bench_voice,
            "voice-alt": bench_voice_alt,
            "voice-real": bench_voice_real,
            "vision": bench_vision,
            "llm": bench_llm,
            "llm-api": bench_llm_api,
            "turns": bench_turns,
        }[name]()
