# Phase 1: Voice Loop Implementation Plan

> Status, 24 December 2026: tasks 0 to 8 are built. Task 9 (acceptance with a real voice) is open. This is kept as the original plan, so some details have changed since: the pre-roll is now 480 ms, not 1.5 s. Current state: [docs/06](../../06-roadmap-and-evaluation.md).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A spoken conversation on the laptop's own mic and speaker. Speech is detected, transcribed by Moonshine, routed, answered by Qwen3-VL 2B and spoken by Piper, with barge-in, at under 1.5 s p50 from end of speech to first audio.

**Architecture:** One asyncio process. Mic frames (16 kHz Int16, 512 samples) go through Silero VAD to an endpointer, then Moonshine STT, then a rule-first router. Fast paths are answered locally. Chat goes to Ollama, streamed and split into sentences, then Piper synthesizes each sentence in a worker thread while the previous one plays. Camera and memory actions answer "not yet" until Phases 2 and 6.

**Tech Stack:** Python 3.12, uv, onnxruntime, useful-moonshine-onnx, piper-tts, faster-whisper (bundled Silero VAD file only, plus the Whisper base fallback), openwakeword 0.4, sounddevice, httpx (Ollama, plus any OpenAI-compatible API when the user configures one), pytest.

**Spec:** [docs/08-development-plan.md](../../08-development-plan.md) (decisions D1 to D5, D10, D12, D16 and the Phase 1 exit criteria), [docs/01-architecture.md](../../01-architecture.md), [docs/03-optimization.md](../../03-optimization.md), [AGENTS.md](../../../AGENTS.md).

## Global Constraints

- Python `>=3.12,<3.13`, managed with uv. Run everything with `uv run`.
- Only Ollama uses the NVIDIA GPU. No PyTorch import under `lumen/`.
- Threads: STT 4, TTS 3, VAD 1, wake word 1. Set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before numeric imports.
- Audio in: 16,000 Hz mono Int16, 512-sample frames (32 ms). Pre-roll 1.5 s (47 frames). End-of-speech silence 300 ms (configurable). Max utterance 15 s.
- Brain: `qwen3-vl:2b-instruct-q4_K_M`, options `num_ctx 4096`, `num_predict 200`, `temperature 0.3`. System prompt byte-identical on every call. History: last 6 turns, text only.
- Ollama must be version 0.40 or newer.
- Every queue is bounded. The mic queue drops the oldest frame. The TTS queue applies backpressure and drops nothing.
- No runtime network call except `http://127.0.0.1:11434`, and an OpenAI-compatible `api_base` only when the user has set `provider = "openai"` (docs/08 D17). Non-local `api_base` must be `https://`. API keys come from the environment variable named by `api_key_env`, and never appear in config, logs, `repr` or error text.
- Tests: `tests/test_<module>.py`, plain `asyncio.run` inside sync tests (no pytest-asyncio). Tests needing models are marked `@pytest.mark.slow`.
- Limits: voice p50 under 1.5 s, p95 under 2.5 s. Idle CPU under 5%. Barge-in stops audio within 300 ms.

## Review Focus

1. No working microphone, or a mic that refuses 16 kHz. Expect a one-line error naming the device and the fix, not a PortAudio traceback. Test added in Task 7.
2. Ollama not running or the model not pulled. Expect a spoken or printed "I can't reach my language model" and the loop keeps running. Test added in Task 5.
3. A TV or a continuous talker keeps VAD high forever. Expect a forced end at 15 s, and the loop continues. Test in Task 2.
4. Laptop speaker echo triggers barge-in on Lumen's own voice. While speaking, barge-in needs VAD probability 0.8 or higher for 200 ms (7 frames). Test added in Task 8.
5. A cough or click produces an empty or one-character transcript. Expect it to be ignored, with no LLM call and no reply. Test added in Task 8.

---

### Task 0: Repository, pinned voice models, Ollama version check

**Files:**
- Create: `.gitignore`, `lumen/config.py` (only `version_at_least` in this task), `tests/test_config.py`
- Modify: `scripts/setup_models.py`

**Interfaces:**
- Produces: `version_at_least(version: str, floor: tuple[int, int]) -> bool` in `lumen/config.py`. Model folders `data/models/moonshine-base/{encoder_model.onnx,decoder_model_merged.onnx}` and `data/models/en_US-lessac-medium.onnx(.json)`.

- [ ] **Step 1: `git init`, and write `.gitignore` containing `.venv/`, `data/`, `__pycache__/`, `*.pyc`**

Run: `git init && git status --short`
Expected: lists `AGENTS.md`, `docs/`, `lumen/`, `pyproject.toml`, `scripts/`, `uv.lock`. No `data/` and no `.venv/`.

- [ ] **Step 2: Write the failing test**

```python
from lumen.config import version_at_least

def test_version_at_least():
    assert version_at_least("0.40.19", (0, 40))
    assert version_at_least("1.2.0", (0, 40))
    assert not version_at_least("0.19.0", (0, 40))
    assert not version_at_least("0.4.0", (0, 40))
```

- [ ] **Step 3: Run it to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL, `ImportError` or `cannot import name 'version_at_least'`

- [ ] **Step 4: Implement `version_at_least` by comparing integer tuples of the first two dotted parts**

- [ ] **Step 5: Extend `scripts/setup_models.py`**

1. Copy the Moonshine base ONNX files into `data/models/moonshine-base/`. Get them by instantiating `moonshine_onnx.MoonshineOnnxModel(model_name="moonshine/base")` once and reading `encoder._model_path` and `decoder._model_path`.
2. Add both Moonshine files and the two Piper files to the SHA-256 pinning, the same way the existing entries work.
3. Call `GET http://127.0.0.1:11434/api/version`, and exit 1 with `"Ollama >= 0.40 required, found X. Update from the tray icon."` when `version_at_least` fails.

- [ ] **Step 6: Verify**

Run: `uv run pytest tests/test_config.py -v && uv run python scripts/setup_models.py`
Expected: test PASS. The script prints no `UNPINNED` or `HASH MISMATCH` lines after you paste in the printed hashes and run it again.

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "chore: repo init, pin Moonshine and Piper models, Ollama version check"
```

### Task 1: Config and profiles

**Files:**
- Modify: `lumen/config.py`
- Create: `config.toml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Config` with fields `profile: str = "laptop-4gb"`, `language: str = "en"`, `wake_word: bool = True`, `end_silence_ms: int = 300`, `direction_style: str = "clock"`, `bind: str = "localhost"`, `provider: str = "ollama"` (or `"openai"`), `api_base: str = ""`, `api_model: str = ""`, `api_key_env: str = "LUMEN_API_KEY"`, `cloud_images: bool = False`, `cloud_memory: bool = False`. `load` raises `ValueError` when `provider == "openai"` and `api_base` or `api_model` is empty, or when `api_base` is not `https://` and its host isn't `localhost`, `127.0.0.1` or `::1`.
  - `load(path: Path) -> Config`
  - `PROFILES: dict[str, dict]`. Key `"laptop-4gb"` = `{"brain": "qwen3-vl:2b-instruct-q4_K_M", "stt": "moonshine-base", "stt_fallback": "whisper-base", "tts": "en_US-lessac-medium", "threads": {"stt": 4, "tts": 3, "vad": 1, "wake": 1, "vision": 2}, "keep_alive": -1}`. Also add a `"cpu"` profile following docs/02.
  - `profile(cfg: Config) -> dict`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from pathlib import Path
from lumen.config import Config, load, profile

def test_missing_file_gives_defaults(tmp_path):
    assert load(tmp_path / "nope.toml") == Config()

def test_values_override(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('language = "ur"\nend_silence_ms = 700\n')
    cfg = load(p)
    assert cfg.language == "ur" and cfg.end_silence_ms == 700

def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('wakeword = false\n')
    with pytest.raises(ValueError, match="wakeword"):
        load(p)

def test_profile_threads():
    assert profile(Config())["threads"] == {"stt": 4, "tts": 3, "vad": 1, "wake": 1, "vision": 2}

def test_unknown_profile_rejected():
    with pytest.raises(ValueError, match="gpu-99gb"):
        profile(Config(profile="gpu-99gb"))

def test_cloud_provider_needs_https(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('provider = "openai"\napi_base = "http://api.example.com/v1"\napi_model = "x"\n')
    with pytest.raises(ValueError, match="https"):
        load(p)

def test_local_openai_compatible_server_allowed(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('provider = "openai"\napi_base = "http://127.0.0.1:1234/v1"\napi_model = "local"\n')
    assert load(p).provider == "openai"

def test_api_key_cannot_live_in_config(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('api_key = "sk-secret"\n')
    with pytest.raises(ValueError, match="api_key") as e:
        load(p)
    assert "sk-secret" not in str(e.value)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL on the import of `Config`

- [ ] **Step 3: Implement with stdlib `tomllib`, rejecting keys that aren't `Config` fields**

- [ ] **Step 4: Write `config.toml` with the defaults as comments, then run the tests**

Run: `uv run pytest tests/test_config.py -v`
Expected: 9 passed

- [ ] **Step 5: Commit** `feat: config and hardware profiles`

### Task 2: Endpointer (pure end-of-speech logic)

**Files:**
- Create: `lumen/audio.py` (only `Endpointer` in this task)
- Test: `tests/test_audio.py`

**Interfaces:**
- Produces: `class Endpointer(threshold: float = 0.5, end_silence_ms: int = 300, min_speech_ms: int = 160, frame_ms: int = 32, max_utterance_ms: int = 15000)` with `feed(prob: float) -> str | None`. It returns `"start"` on the frame where speech has lasted `min_speech_ms`, `"end"` on the frame where silence after a start reaches `end_silence_ms` or the utterance reaches `max_utterance_ms`, and `None` otherwise. After `"end"` it resets itself.

- [ ] **Step 1: Write the failing tests**

```python
from lumen.audio import Endpointer

def run(ep, probs):
    return [ep.feed(p) for p in probs]

def test_silence_never_starts():
    assert set(run(Endpointer(), [0.1] * 100)) == {None}

def test_start_after_min_speech_then_end_after_silence():
    out = run(Endpointer(), [0.9] * 5 + [0.1] * 10)
    assert out[4] == "start"            # 5 x 32 ms = 160 ms
    assert out.index("end") == 5 + 9    # 10th silent frame: 320 ms >= 300
    assert out.count("start") == 1 and out.count("end") == 1

def test_short_blip_ignored():
    assert set(run(Endpointer(), [0.9] * 3 + [0.1] * 20)) == {None}

def test_forced_end_at_max_utterance():
    out = run(Endpointer(max_utterance_ms=3200), [0.9] * 200)
    assert out.count("end") >= 1
    assert out.index("end") <= 100      # 3200 / 32

def test_resets_after_end():
    ep = Endpointer()
    run(ep, [0.9] * 5 + [0.1] * 10)
    assert run(ep, [0.9] * 5)[4] == "start"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_audio.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement `Endpointer` with frame counters, not timestamps**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_audio.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit** `feat: VAD endpointer`

### Task 3: VAD and STT model wrappers

**Files:**
- Modify: `lumen/audio.py`
- Create: `tests/conftest.py`
- Test: `tests/test_audio.py`

**Interfaces:**
- Consumes: `profile(cfg)["threads"]` (Task 1)
- Produces:
  - `class Vad(model_path: Path, threads: int = 1)` with `prob(frame: np.ndarray) -> float`, where `frame` is 512 Int16 or float32 samples. Keeps 64 samples of context plus the `h`/`c` state (each `(1,1,128)` float32). The ONNX input is named `input` with shape `(1, 576)`. Also `reset() -> None`.
  - `vad_model_path() -> Path`, which returns `faster_whisper/assets/silero_vad_v6.onnx`.
  - `class Stt(model_dir: Path, threads: int = 4)` with `transcribe(audio: np.ndarray) -> str` (float32 at 16 kHz). Construct with `MoonshineOnnxModel(models_dir=str(model_dir), model_name="base")`, then rebuild `encoder` and `decoder` as `onnxruntime.InferenceSession(path, opts)` with `intra_op_num_threads=threads`. Decode with `moonshine_onnx.load_tokenizer().decode_batch(...)[0].strip()`.
  - Fixture `speech_16k(text: str) -> np.ndarray` in `conftest.py`. It synthesizes with Piper and resamples 22,050 Hz to 16,000 Hz with `scipy.signal.resample_poly(a, 320, 441)`.

- [ ] **Step 1: Write the failing tests (slow)**

```python
import numpy as np, pytest
from lumen.audio import Vad, Stt, vad_model_path
from lumen.config import PROFILES
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "data" / "models"

@pytest.mark.slow
def test_vad_silence_vs_speech(speech_16k):
    vad = Vad(vad_model_path())
    assert max(vad.prob(np.zeros(512, np.int16)) for _ in range(20)) < 0.2
    vad.reset()
    a = speech_16k("Where did I leave my keys?")
    probs = [vad.prob(a[i:i + 512]) for i in range(0, len(a) - 512, 512)]
    assert max(probs) > 0.5

@pytest.mark.slow
def test_vad_rejects_wrong_frame_size():
    with pytest.raises(ValueError, match="512"):
        Vad(vad_model_path()).prob(np.zeros(480, np.int16))

@pytest.mark.slow
def test_stt_transcribes_command(speech_16k):
    text = Stt(MODELS / "moonshine-base").transcribe(speech_16k("Where did I leave my keys?"))
    assert "keys" in text.lower()
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_audio.py -m slow -v`
Expected: FAIL, `ImportError` for `Vad`

- [ ] **Step 3: Implement `Vad`, `vad_model_path`, `Stt` and the `speech_16k` fixture**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_audio.py -m slow -v`
Expected: 3 passed

- [ ] **Step 5: Commit** `feat: Silero VAD and Moonshine STT wrappers`

### Task 4: Router (D2) with its labelled set

**Files:**
- Create: `lumen/router.py`, `tests/data/router_cases.tsv`
- Test: `tests/test_router.py`

**Interfaces:**
- Produces:
  - `class Route(NamedTuple): action: str; arg: str`
  - `ACTIONS = ("stop", "pause", "resume", "time", "date", "look", "read_text", "find_object", "remember", "chat")`
  - `rule_route(text: str) -> Route | None`
  - `async def llm_route(text: str, client: httpx.AsyncClient, model: str) -> Route`. It calls Ollama `/api/chat` with `format` set to a JSON schema whose `action` enum is `look, read_text, find_object, remember, chat`, at `temperature 0` and `num_predict 40`. It returns `Route("chat", text)` on any HTTP or JSON error.
  - `async def route(text, client, model) -> Route`: the rules first, then `llm_route`.

Argument rules: `find_object` takes the noun phrase after "my", "the" or "a", with trailing punctuation stripped. `remember` takes the text after "remember (that)", "don't forget (that)" or "note that". `look` takes the full question.

- [ ] **Step 1: Write `tests/data/router_cases.tsv`**

Use the columns `text<TAB>action<TAB>arg` and at least 100 rows: about 15 per action, plus paraphrases. Have someone other than the rule author write at least 50 rows, before the rules exist. Include the 12 prompts from `docs/08` section 1.

- [ ] **Step 2: Write the failing tests**

```python
import asyncio, csv, httpx, pytest
from pathlib import Path
from lumen.router import Route, rule_route, route

@pytest.mark.parametrize("text,expected", [
    ("Where did I leave my keys?", Route("find_object", "keys")),
    ("Can you find my glasses?", Route("find_object", "glasses")),
    ("Read the label on this bottle for me.", Route("read_text", "")),
    ("What does this letter say?", Route("read_text", "")),
    ("Remember that my locker code is 4512.", Route("remember", "my locker code is 4512")),
    ("Don't forget that Ali owes me 2000 rupees.", Route("remember", "Ali owes me 2000 rupees")),
    ("Stop.", Route("stop", "")),
    ("What time is it?", Route("time", "")),
    ("What colour is this shirt?", Route("look", "What colour is this shirt?")),
    ("Tell me a short joke about cats.", None),
])
def test_rule_route(text, expected):
    assert rule_route(text) == expected

def test_llm_route_falls_back_to_chat_on_error():
    def boom(request): raise httpx.ConnectError("down")
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as c:
            return await route("How many days are in a leap year?", c, "m")
    assert asyncio.run(go()) == Route("chat", "How many days are in a leap year?")

@pytest.mark.slow
def test_router_accuracy_on_labelled_set():
    rows = list(csv.reader((Path(__file__).parent / "data" / "router_cases.tsv").open(encoding="utf-8"), delimiter="\t"))
    async def go():
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", timeout=60) as c:
            return [await route(t, c, "qwen3-vl:2b-instruct-q4_K_M") for t, _, _ in rows]
    got = asyncio.run(go())
    acc = sum(g.action == a for g, (_, a, _) in zip(got, rows)) / len(rows)
    print(f"router accuracy {acc:.2%} on {len(rows)} cases")
    assert len(rows) >= 100 and acc >= 0.90
```

- [ ] **Step 3: Run them to verify they fail**

Run: `uv run pytest tests/test_router.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 4: Implement the rules as one ordered list of `(compiled regex, action, arg-extractor)`, the first match winning, then `llm_route` and `route`**

- [ ] **Step 5: Run the fast tests, then the accuracy gate with Ollama running**

Run: `uv run pytest tests/test_router.py -v && uv run pytest tests/test_router.py -m slow -s`
Expected: 11 passed, then `router accuracy >= 90%`. If it's under 90%, add few-shot examples to the `llm_route` system prompt (docs/08, D2) and run again. Don't overfit the rules to the test rows written by the second person.

- [ ] **Step 6: Commit** `feat: rule-first router with JSON-schema fallback`

### Task 5: Brain (Ollama streaming and sentence splitting)

**Files:**
- Create: `lumen/brain.py`
- Modify: `lumen/bench.py` (import `SYSTEM` from `lumen.brain` instead of defining it)
- Test: `tests/test_brain.py`

**Interfaces:**
- Produces:
  - `SYSTEM: str`, moved verbatim from `lumen/bench.py`
  - `split_sentences(chunks: Iterable[str], first_min_chars: int = 5, min_chars: int = 20) -> Iterator[str]`. It emits a sentence when a terminator (`.`, `!`, `?` followed by whitespace or the end) sits at index `first_min_chars - 1` or later for the first sentence, or `min_chars - 1` or later after that. It flushes the remainder at the end and never emits empty strings.
  - `class Brain(client: httpx.AsyncClient, model: str, keep_alive: int | str = -1, history_turns: int = 6)` with `async def reply(text: str, image_b64: str | None = None) -> AsyncIterator[str]`, which yields sentences, and `history: list[dict]` (text only).
  - `OFFLINE_REPLY = "I can't reach my language model right now."`

- [ ] **Step 1: Write the failing tests**

```python
import asyncio, json, httpx
from lumen.brain import Brain, split_sentences, OFFLINE_REPLY

def test_split_first_sentence_early_and_skips_abbreviation():
    out = list(split_sentences(["Sure. Dr. Smith ", "is in room four today. Bye"]))
    assert out == ["Sure.", "Dr. Smith is in room four today.", "Bye"]

def test_split_handles_question_and_exclaim():
    assert list(split_sentences(["Is it on? ", "Yes it is definitely on! ok"])) == ["Is it on?", "Yes it is definitely on!", "ok"]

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
    def boom(req): raise httpx.ConnectError("refused")
    b = Brain(httpx.AsyncClient(transport=httpx.MockTransport(boom)), "m")
    assert collect(b, "hello") == [OFFLINE_REPLY]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_brain.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement `split_sentences` with a buffer and one regex search starting from the minimum index, then `Brain.reply`**

`reply` posts to `/api/chat` with `stream: true`, sends `[system, *history, user(+images)]` and the options listed in Global Constraints, and parses NDJSON with `aiter_lines`. The assistant text goes into the history even if the task is cancelled partway (`try/finally`). `httpx.HTTPError` yields `OFFLINE_REPLY`.

- [ ] **Step 4: Run the tests, including bench still importing**

Run: `uv run pytest tests/test_brain.py -v && uv run python -c "import lumen.bench"`
Expected: 6 passed, and no import error

- [ ] **Step 5: Commit** `feat: brain streaming with sentence splitting`

### Task 5b: Optional OpenAI-compatible API provider (D17)

**Files:**
- Modify: `lumen/brain.py`, `lumen/bench.py` (add an `llm-api` group)
- Test: `tests/test_brain.py`

**Interfaces:**
- Consumes: `Config.provider`, `api_base`, `api_model`, `api_key_env`, `cloud_images` (Task 1). `Brain`, `split_sentences`, `OFFLINE_REPLY` (Task 5).
- Produces:
  - The `Brain` constructor gains `provider: str = "ollama"`, `api_base: str = ""`, `api_key: str | None = None` (excluded from `repr`), `allow_images: bool = False`, `fallback: "Brain | None" = None` and `first_token_timeout_s: float = 3.0`
  - `Brain.last_usage: dict | None`, taken from the API's `usage` (`prompt_tokens`, `completion_tokens`)
  - `FALLBACK_NOTE = "The online model isn't answering, so I'm using the local one."`
  - `brain_from_config(cfg: Config, client: httpx.AsyncClient) -> Brain`. For `provider == "openai"`, it returns a cloud `Brain` whose `fallback` is the local Ollama `Brain`. The key comes from `os.environ[cfg.api_key_env]`. A missing key raises `ValueError` naming the variable, never a value.
- Request format (`provider == "openai"`): `POST {api_base}/chat/completions`, header `Authorization: Bearer <key>`, body `{"model", "messages", "stream": true, "max_tokens": 200, "temperature": 0.3, "stream_options": {"include_usage": true}}`. An image goes in as a content part `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`. The response is SSE: `data: {...}` lines until `data: [DONE]`, with text in `choices[0].delta.content`.
- Behaviour:
  - An image on a cloud `Brain` with `allow_images=False` goes to `fallback` and is never sent to the cloud.
  - Any `httpx.HTTPError`, or no token within `first_token_timeout_s`, yields `FALLBACK_NOTE` once, then the fallback's sentences.
  - An error after the first token ends the reply. The sentences already spoken stand.
  - The router's JSON fallback (Task 4) stays on local Ollama in every configuration.

- [ ] **Step 1: Write the failing tests**

```python
from lumen.brain import FALLBACK_NOTE

def sse(*parts, usage=None):
    rows = [{"choices": [{"delta": {"content": p}}]} for p in parts]
    if usage:
        rows.append({"choices": [], "usage": usage})
    return ("\n\n".join(f"data: {json.dumps(r)}" for r in rows) + "\n\ndata: [DONE]\n\n").encode()

def cloud(handler, **kw):
    return Brain(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "gpt-x", provider="openai",
                 api_base="https://api.example.com/v1", api_key="sk-test", **kw)

def test_openai_provider_streams_and_records_usage():
    seen = {}
    def handler(req):
        seen["auth"], seen["url"], seen["body"] = req.headers["authorization"], str(req.url), json.loads(req.content)
        return httpx.Response(200, content=sse("Hello there. ", "How can I help today?",
                                               usage={"prompt_tokens": 50, "completion_tokens": 9}))
    b = cloud(handler)
    assert collect(b, "hi") == ["Hello there.", "How can I help today?"]
    assert seen["auth"] == "Bearer sk-test" and seen["url"].endswith("/chat/completions")
    assert seen["body"]["stream"] is True and seen["body"]["max_tokens"] == 200
    assert b.last_usage == {"prompt_tokens": 50, "completion_tokens": 9}
    assert "sk-test" not in repr(b)

def test_cloud_failure_falls_back_to_local_once():
    def boom(req): raise httpx.ConnectError("no internet")
    local = Brain(httpx.AsyncClient(transport=ollama_stream("Local answer here.")), "m")
    assert collect(cloud(boom, fallback=local), "hi") == [FALLBACK_NOTE, "Local answer here."]

def test_images_stay_local_unless_allowed():
    sent = []
    def handler(req):
        sent.append(req)
        return httpx.Response(200, content=sse("cloud"))
    local = Brain(httpx.AsyncClient(transport=ollama_stream("Two cats on a sofa.")), "m")
    assert collect(cloud(handler, fallback=local), "what is this", image="QUJD") == ["Two cats on a sofa."]
    assert sent == []

def test_images_sent_as_data_url_when_allowed():
    seen = {}
    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, content=sse("Two cats."))
    collect(cloud(handler, allow_images=True), "what is this", image="QUJD")
    parts = seen["body"]["messages"][-1]["content"]
    assert {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}} in parts
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_brain.py -v`
Expected: the 4 new tests FAIL (`ImportError: FALLBACK_NOTE`)

- [ ] **Step 3: Implement the second backend as one private async generator next to the Ollama one, chosen by `provider` inside `reply`**

Keep the history, `split_sentences` and the cancellation handling shared. Wrap the first-token wait in `asyncio.timeout(first_token_timeout_s)`.

- [ ] **Step 4: Add `bench llm-api`**

It reads `config.toml`, skips with a message when `provider != "openai"`, and otherwise records first-sentence p50/p95 over 6 text turns plus `last_usage`, under the bench name `llm.api.<api_model>`. Never record the key or the base URL's query string.

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_brain.py -v`
Expected: 10 passed

- [ ] **Step 6: Commit** `feat: optional OpenAI-compatible brain provider with local fallback`

### Task 6: Mouth (Piper TTS and the pipelined playback queue)

**Files:**
- Create: `lumen/speech.py`
- Test: `tests/test_speech.py`

**Interfaces:**
- Produces:
  - `piper_voice(path: Path, threads: int = 3) -> tuple[Callable[[str], np.ndarray], int]`, which returns a `synth` that gives Int16 audio, plus the sample rate (22,050 for lessac medium). It rebuilds `voice.session` with `intra_op_num_threads=threads`.
  - `class Mouth(synth: Callable[[str], np.ndarray], play: Callable[[np.ndarray], Awaitable[None]], max_queue: int = 4)` with `async def speak(sentences: AsyncIterator[str]) -> None`, `stop() -> None` and the property `speaking: bool`. Synthesis runs in `asyncio.to_thread` and overlaps with playback of the previous sentence.

- [ ] **Step 1: Write the failing tests**

```python
import asyncio, time, numpy as np
from lumen.speech import Mouth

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
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_speech.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement**

A producer task synthesizes into `asyncio.Queue(maxsize=max_queue)`, and the consumer awaits `play`. `stop()` cancels both and clears the queue.

- [ ] **Step 4: Add the slow test `test_piper_first_sentence_under_250ms`**

```python
@pytest.mark.slow
def test_piper_first_sentence_under_250ms():
    synth, sr = piper_voice(MODELS / "en_US-lessac-medium.onnx")
    synth("Ready.")
    t0 = time.perf_counter()
    a = synth("Sure, here is what I can see.")
    assert sr == 22050 and a.dtype == np.int16 and (time.perf_counter() - t0) < 0.25
```

Run: `uv run pytest tests/test_speech.py -v && uv run pytest tests/test_speech.py -m slow -v`
Expected: 3 passed, then 1 passed

- [ ] **Step 5: Commit** `feat: Piper mouth with pipelined playback and stop`

### Task 7: Laptop devices

**Files:**
- Create: `lumen/devices.py`
- Test: `tests/test_devices.py`

**Interfaces:**
- Produces:
  - `put_drop_oldest(q: asyncio.Queue, item) -> None`
  - `class DeviceError(RuntimeError)`
  - `class LaptopAudio(block: int = 512, rate: int = 16000)` with `async def frames() -> AsyncIterator[np.ndarray]` (Int16, length 512, from a `sounddevice.InputStream` callback through `loop.call_soon_threadsafe(put_drop_oldest, q, frame)` into `asyncio.Queue(maxsize=62)`), `async def play(audio: np.ndarray, rate: int) -> None` and `stop_playback() -> None`
  - `enter_pressed() -> bool`, using `msvcrt.kbhit()` and `msvcrt.getwch() == "\r"`

- [ ] **Step 1: Write the failing tests**

```python
import asyncio, pytest
from lumen.devices import put_drop_oldest, LaptopAudio, DeviceError

def test_put_drop_oldest_keeps_newest():
    q = asyncio.Queue(maxsize=2)
    for i in range(5):
        put_drop_oldest(q, i)
    assert [q.get_nowait(), q.get_nowait()] == [3, 4]

def test_missing_mic_gives_clear_error(monkeypatch):
    import sounddevice as sd
    def broken(*a, **k): raise sd.PortAudioError("Invalid sample rate")
    monkeypatch.setattr(sd, "InputStream", broken)
    async def go():
        async for _ in LaptopAudio().frames():
            break
    with pytest.raises(DeviceError, match="16000 Hz"):
        asyncio.run(go())
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_devices.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement**

Wrap `sd.PortAudioError` as `DeviceError(f"Microphone could not open at 16000 Hz mono: {e}. Check Windows Settings > System > Sound > Input.")`. `play` uses `sd.play` plus a non-blocking wait polled with `asyncio.sleep(0.02)`, and `stop_playback` calls `sd.stop()`.

- [ ] **Step 4: Run the tests, then a manual check**

Run: `uv run pytest tests/test_devices.py -v`
Expected: 2 passed

Manual: `uv run python -c "import asyncio; from lumen.devices import LaptopAudio; ..."` (record 3 s, play it back). Expected: you hear yourself.

- [ ] **Step 5: Commit** `feat: laptop mic and speaker with bounded queue`

### Task 8: Ears, barge-in and the main loop

**Files:**
- Modify: `lumen/audio.py` (add `Ears`, `WakeWord`)
- Create: `lumen/__main__.py`
- Modify: `lumen/bench.py` (add `append_jsonl` and a `turns` report)
- Test: `tests/test_audio.py`, `tests/test_main.py`

**Interfaces:**
- Consumes: `Endpointer`, `Vad`, `Stt` (Tasks 2 and 3), `route` (4), `Brain` (5), `Mouth`, `piper_voice` (6), `LaptopAudio`, `enter_pressed` (7)
- Produces:
  - `class Ears(prob: Callable[[np.ndarray], float], endpointer: Endpointer, preroll_frames: int = 47)` with `async def utterances(frames: AsyncIterator[np.ndarray]) -> AsyncIterator[np.ndarray]` (float32 in [-1, 1], pre-roll plus speech), the property `last_prob: float`, and `barge_in(speaking: bool) -> bool`. While speaking, `barge_in` returns True after 7 consecutive frames with `last_prob >= 0.8`. While not speaking, it always returns False.
  - `class WakeWord(model_path: Path)` with `hit(frame: np.ndarray) -> bool`. It buffers to 1,280 samples, and a score above 0.5 counts as a hit.
  - `async def handle(text: str, deps) -> AsyncIterator[str]` in `__main__.py`. It ignores a transcript with fewer than 2 word characters (yields nothing), answers fast paths locally, gives `"I can't use the camera yet."` for look, read_text and find_object, gives `"I can't remember things yet."` for remember, and sends `chat` to `Brain.reply`.
  - `append_jsonl(path: Path, row: dict) -> None` in `lumen/bench.py`, and `python -m lumen.bench turns`, which prints p50 and p95 of `first_audio_ms` from `data/logs/turns.jsonl`.
  - Each turn log row: `{"at", "stt_ms", "route", "route_ms", "first_sentence_ms", "first_audio_ms", "barge_in": bool}`, with all times in ms from end of speech. No transcript text unless `--debug`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_audio.py (append)
import asyncio, numpy as np
from lumen.audio import Ears, Endpointer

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
    assert len(out[0]) >= (10 + 9) * 512          # speech + silence until end
    assert len(out[0]) <= (20 + 10 + 10) * 512    # never more than pre-roll + speech + tail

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
```

```python
# tests/test_main.py
import asyncio
from lumen.__main__ import handle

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
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_audio.py tests/test_main.py -v`
Expected: FAIL, `ImportError` for `Ears` and `handle`

- [ ] **Step 3: Implement `Ears`, `WakeWord`, `handle` and `main()`**

`main()` does the following:

1. Set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` before numeric imports.
2. Load the config and profile, and check the Ollama version (warn if VRAM in use is over 500 MB, D11).
3. Warm up: STT on 0.5 s of silence, `synth("Ready.")`, and a one-token Ollama call with `keep_alive=-1`.
4. Say "Ready".
5. Loop: wait for the wake word or Enter, take the next utterance from `Ears`, transcribe, handle, speak, and log the turn.

A watcher task checks `ears.barge_in(mouth.speaking)` on every frame. When it fires, it calls `mouth.stop()` and cancels the turn task.

- [ ] **Step 4: Run all fast tests**

Run: `uv run pytest -v`
Expected: all fast tests pass (about 25)

- [ ] **Step 5: Commit** `feat: ears, barge-in and main voice loop`

### Task 9: Phase 1 acceptance

**Files:**
- Create: `scripts/record_testset.py`
- Modify: `lumen/bench.py` (add a `voice-real` group), `docs/02-models-and-hardware.md` (the measured table)

**Interfaces:**
- Produces: `scripts/record_testset.py`, which reads `data/testsets/voice/prompts.txt` (one sentence per line) and records each prompt for 5 s at 16 kHz into `data/testsets/voice/NNN.wav`. Also `python -m lumen.bench voice-real`, which reports WER and p50/p95 for Moonshine base and Whisper base int8 over those files.

- [ ] **Step 1: Record 50 of your own commands in a normal room, with the laptop mic**

Run: `uv run python scripts/record_testset.py`
Expected: 50 WAV files in `data/testsets/voice/`

- [ ] **Step 2: Measure real-speech WER**

Run: `uv run python -m lumen.bench voice-real`
Expected: two JSON lines. If Moonshine base WER is over 10%, stop and compare the Moonshine v2 streaming models before continuing (docs/08, Phase 1 risk).

- [ ] **Step 3: Use it for 30 commands, then report**

Run: `uv run python -m lumen` (talk to it for 30 turns, including 3 deliberate interruptions), then `uv run python -m lumen.bench turns`
Expected: `first_audio_ms` p50 under 1,500 and p95 under 2,500. All 3 barge-ins stop audio within 300 ms (count the turns logged with `barge_in: true`).

- [ ] **Step 4: Idle and offline checks**

Leave it listening for 2 minutes. Task Manager shows the Python process averaging under 5% CPU. Then turn Wi-Fi off and repeat 5 turns. Expected: all 5 work.

- [ ] **Step 5: Write the numbers into the measured table in docs/02 and commit**

```bash
git add -A && git commit -m "test: phase 1 acceptance numbers"
```
