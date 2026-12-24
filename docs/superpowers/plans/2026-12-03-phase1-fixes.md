# Phase 1 Fixes Implementation Plan

> Status, 24 December 2026: all six tasks (F1 to F6) are done, in commit 47dc4e8. The rehearsal on 24 December then found and fixed further bugs, described in [docs/09](../../09-research-foundation.md#7-results-so-far).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the problems found when Phase 1 was reviewed (3 December 2026), before the manual acceptance run (Phase 1 plan, Task 9).

**Architecture:** No new modules. Every change is local to `router.py`, `audio.py`, `brain.py`, `__main__.py` or `.gitignore`, and each comes with a test that fails today.

**Tech Stack:** unchanged from the [Phase 1 plan](2026-12-03-phase1-voice-loop.md).

**Spec:** [docs/08-development-plan.md](../../08-development-plan.md), [AGENTS.md](../../../AGENTS.md) and the Phase 1 plan. The findings below come from an independent review: reading the code, rerunning all tests, a held-out router check and a startup smoke test.

## What the review found

| # | Finding | Evidence | Severity |
|---|---|---|---|
| 1 | The router is tuned to its own test set | 99.08% on `router_cases.tsv` (written by the same author as the rules), but 31 of 42 (74%) on sentences the author never saw. 9 of the 11 misses were rules matching too widely: "Where is the nearest hospital?", "Where are you from?", "Find me a good movie", "Spot the difference between...", "What is the time complexity of binary search?", "Do you remember what my locker code is?", "Remember when we talked about Mars?" | high |
| 2 | `wake_word = false` means always listening, not push-to-talk | `__main__.py` only checks `armed_until` when `wake is not None`, so every utterance is processed. That includes Lumen's own voice picked up by the laptop mic, which then cancels the reply it's speaking. | high |
| 3 | After a barge-in, the user's new command is ignored | A turn sets `armed_until = 0`, so the interrupting sentence arrives unarmed and is skipped in wake-word mode | medium |
| 4 | The GPU stays occupied after Lumen exits | `keep_alive = -1` leaves 2.6 GB loaded in VRAM until Ollama restarts. Seen in the smoke test: the second launch warned that 2,893 MB was already in use. | medium |
| 5 | The VRAM warning fires on Lumen's own model | `_check_ollama` compares total VRAM with 500 MB without subtracting models Ollama already has loaded | low |
| 6 | `language` other than `en` does nothing | `Stt` is always Moonshine, while `config.toml` says "other codes use Whisper base". docs/08 D3 promises the Whisper base fallback. | medium |
| 7 | The system prompt is stale | It tells the model to "use the tools" (there are none since D2) and says it "runs entirely on the user's own laptop", which is false in cloud mode | low |
| 8 | A crash inside a turn is silent | Any exception other than `CancelledError` in `process_utterance` ends the task with no spoken reply and an unretrieved-exception warning | low |
| 9 | Repo hygiene | `kernel.errors.txt` (an Intel GPU compiler dump left by the OpenVINO benchmarks), `.kiro/` and `.serena/` (editor tool settings) aren't ignored | low |

Verified as good, so leave alone: endpointer, VAD, STT wrapper, Mouth, devices, config validation, API key handling, the OpenAI-compatible backend with local fallback, turn logging without transcripts, thread budgets, startup 7.7 s, idle CPU 0.34%, RSS 884 MB.

## Global Constraints

Everything in the Phase 1 plan's Global Constraints still applies. In addition:

- Don't edit the rows of `tests/data/router_heldout.tsv` or lower any accuracy gate.
- Fix the router by making the rules narrower and more general, not by adding phrases copied from the held-out file. A fresh, private held-out set will be run after this work. Rules tuned to individual sentences will fail it.
- Rules have to be precise. When a sentence is ambiguous, let it fall through to `llm_route`.

## Review Focus

1. Chat questions that use "where", "find", "spot", "look", "remember" or "time" but have nothing to do with the camera, memory or the clock. They should end up as `chat` (Task F1).
2. Lumen hearing its own voice through the laptop speakers. Its own speech must never start a new turn (Task F2).
3. Quitting with Ctrl+C or closing the window. The brain must leave VRAM within a few seconds (Task F3).

---

### Task F1: Router precision

**Files:**
- Create: `tests/data/router_heldout.tsv` (the rows below, verbatim, tab-separated, columns `text`, `action`, `arg`; `arg` may be empty)
- Modify: `lumen/router.py`, `tests/test_router.py`

**Interfaces:** unchanged (`rule_route`, `llm_route`, `route`, `Route`, `ACTIONS`).

Rule changes, as principles:
- `find_object` only when the object is clearly a personal belonging: "where did I leave/put ...", "where is/are/'s my ...", "have you seen my ...", "help me find/look for my ...", "find my ...", "is my ... (here|around|on the ...)". Bare "where is", "find", "locate", "spot" and "look for" with no "my" go to the LLM.
- `remember` only for an instruction: at the start of the sentence ("remember (that) ...", "don't forget (that) ...", "note that ...", "make a note ...", "save (that|this) ..."), or at the end (", remember (it|that)"). Questions and stories ("do you remember ...", "remember when ...", "remember what ...") go to the LLM.
- `time` only when the whole sentence is asking for the time now ("what time is it", "what's the time (now)", "tell me the time"), with an optional lead-in like "got a minute?". "The time complexity", "what time does X" and so on go to the LLM.
- `stop` also accepts a short lead-in ("ok", "okay", "alright", "hey").
- `date` also covers "what's today" and "what day is today".

Held-out rows (`tests/data/router_heldout.tsv`):

```
I can't find my phone, can you help?	find_object	phone
Any idea where my wallet went?	find_object	wallet
Is my water bottle somewhere on the desk?	find_object	water bottle
Help me look for the TV remote.	find_object	TV remote
Where's my charger?	find_object	charger
What's on the table?	look	What's on the table?
Can you see anything on the floor?	look	Can you see anything on the floor?
Describe what you see.	look	Describe what you see.
Is the door open?	look	Is the door open?
Which of these two shirts is darker?	look	Which of these two shirts is darker?
How many people are in the room?	look	How many people are in the room?
Tell me what this is.	look	Tell me what this is.
Is this banana ripe?	look	Is this banana ripe?
What's the expiry date on this carton?	read_text	
Can you read this for me?	read_text	
What does the screen say?	read_text	
Read me the instructions on the back.	read_text	
What's the price on this tag?	read_text	
My sister's birthday is on the fourth of March, remember it.	remember	My sister's birthday is on the fourth of March
Save the wifi password, it's sunflower22.	remember	the wifi password, it's sunflower22
Make a note: dentist on Friday at 3.	remember	dentist on Friday at 3
Where is the nearest hospital?	chat	Where is the nearest hospital?
Where are you from?	chat	Where are you from?
Can you find me a recipe for biryani?	chat	Can you find me a recipe for biryani?
Find me a good movie to watch.	chat	Find me a good movie to watch.
Do you remember what my locker code is?	chat	Do you remember what my locker code is?
How do I boil an egg?	chat	How do I boil an egg?
What time does the sun set in winter?	chat	What time does the sun set in winter?
Tell me something interesting.	chat	Tell me something interesting.
Spot the difference between a crocodile and an alligator.	chat	Spot the difference between a crocodile and an alligator.
Look, I just want to talk for a bit.	chat	Look, I just want to talk for a bit.
What is the time complexity of binary search?	chat	What is the time complexity of binary search?
Where is Lahore?	chat	Where is Lahore?
Remember when we talked about Mars?	chat	Remember when we talked about Mars?
Read me a short poem.	chat	Read me a short poem.
Got a minute? What's the time now?	time	
What's today?	date	
Okay stop.	stop	
Stop listening for a while.	pause	
Where do penguins live?	chat	Where do penguins live?
Can you look up the capital of Peru?	chat	Can you look up the capital of Peru?
Is it going to rain later?	chat	Is it going to rain later?
```

- [ ] **Step 1: Write the failing tests**

```python
HELDOUT = Path(__file__).parent / "data" / "router_heldout.tsv"

def _rows(path):
    return list(csv.reader(path.open(encoding="utf-8"), delimiter="\t"))

def test_rules_never_wrong_on_heldout():
    """Rules may pass on a sentence (None), but when they decide, they must be right."""
    wrong = [(t, a, rule_route(t).action) for t, a, _ in _rows(HELDOUT)
             if rule_route(t) is not None and rule_route(t).action != a]
    assert wrong == []

@pytest.mark.slow
@pytest.mark.parametrize("name", ["router_cases.tsv", "router_heldout.tsv"])
def test_router_accuracy(name):
    rows = _rows(Path(__file__).parent / "data" / name)
    async def go():
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", timeout=60) as c:
            return [await route(t, c, "qwen3-vl:2b-instruct-q4_K_M") for t, _, _ in rows]
    got = asyncio.run(go())
    acc = sum(g.action == a for g, (_, a, _) in zip(got, rows)) / len(rows)
    print(f"{name}: {acc:.2%} on {len(rows)}")
    assert acc >= 0.90
```

Replace the old `test_router_accuracy_on_labelled_set` with the parametrized test.

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_router.py -v`
Expected: `test_rules_never_wrong_on_heldout` FAILS, listing 9 wrong rule decisions

- [ ] **Step 3: Narrow the rules following the principles above. If the LLM fallback now gets borderline chat sentences wrong, add more general few-shot examples to `_ROUTER_SYSTEM`, not copies of held-out rows.**

- [ ] **Step 4: Run all the router tests**

Run: `uv run pytest tests/test_router.py -v && uv run pytest tests/test_router.py -m slow -s`
Expected: fast tests pass. Both files print 90% or higher.

### Task F2: One listening gate (push-to-talk, echo, barge-in)

**Files:**
- Modify: `lumen/audio.py` (`Ears` gains `on_start: Callable[[], None] | None = None`, called on the frame where the endpointer emits `"start"`), `lumen/__main__.py`
- Test: `tests/test_main.py`, `tests/test_audio.py`

**Interfaces:**
- Produces: `class Gate` in `lumen/__main__.py` with:
  - `arm(now: float, seconds: float = 10.0) -> None`
  - `utterance_started(now: float, speaking: bool) -> None`
  - `barge_in(now: float) -> None` (arms the gate and clears the echo flag)
  - `should_process(now: float) -> bool`
  - `turn_started() -> None` (disarms)

  `should_process` is True only if the gate was armed (wake word, Enter or barge-in) at the time the utterance ends, and the utterance didn't start while Lumen was speaking, unless a barge-in fired during that utterance.
- Behaviour: `wake_word = false` means Enter only. Wake-word mode means the wake word or Enter. `paused` still blocks everything except Enter and "resume".

- [ ] **Step 1: Write the failing tests**

```python
from lumen.__main__ import Gate

def test_unarmed_utterance_dropped():
    assert not Gate().should_process(now=5.0)

def test_enter_or_wake_arms_for_ten_seconds():
    g = Gate(); g.arm(now=0.0)
    assert g.should_process(now=9.0) and not Gate().should_process(now=9.0)
    g2 = Gate(); g2.arm(now=0.0)
    assert not g2.should_process(now=10.5)

def test_own_voice_is_not_a_command():
    g = Gate(); g.arm(now=0.0)
    g.utterance_started(now=1.0, speaking=True)
    assert not g.should_process(now=2.0)

def test_barge_in_command_is_processed():
    g = Gate(); g.turn_started()
    g.utterance_started(now=1.0, speaking=True)
    g.barge_in(now=1.3)
    assert g.should_process(now=2.5)
```

```python
# tests/test_audio.py
def test_ears_calls_on_start_once_per_utterance():
    probs = [0.1] * 5 + [0.9] * 10 + [0.1] * 12
    starts = []
    ears = Ears(scripted(probs), Endpointer(), on_start=lambda: starts.append(1))
    async def go():
        return [u async for u in ears.utterances(frames(len(probs)))]
    asyncio.run(go())
    assert starts == [1]
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_main.py tests/test_audio.py -v`
Expected: FAIL, `ImportError: Gate` and an unexpected keyword `on_start`

- [ ] **Step 3: Implement `Gate` and `on_start`, and replace the `armed_until` and `wake is not None` checks in `run_loop` with the `Gate`**

The wake word hit and Enter call `gate.arm`. Barge-in calls `gate.barge_in`. `on_start` calls `gate.utterance_started(loop.time(), mouth.speaking)`. Starting a turn calls `gate.turn_started()`.

- [ ] **Step 4: Run all fast tests**

Run: `uv run pytest -v`
Expected: all pass

### Task F3: Free the GPU on exit, and an honest VRAM warning

**Files:**
- Modify: `lumen/__main__.py`
- Test: `tests/test_main.py`

**Interfaces:**
- Produces:
  - `async def release_brain(client: httpx.AsyncClient, model: str) -> None`, which POSTs `/api/generate` with `{"model": model, "keep_alive": 0}` and ignores `httpx.HTTPError`
  - `foreign_vram_mb(used_mb: int, ps: dict) -> int`, which returns `used_mb` minus the sum of `size_vram / 2**20` over `ps["models"]`, never below 0
- Behaviour: `run_loop` calls `release_brain` in a `finally` block, so it runs on Ctrl+C, a `DeviceError` and a normal exit. The startup warning uses `foreign_vram_mb` with a 500 MB threshold.

- [ ] **Step 1: Write the failing tests**

```python
import asyncio, json, httpx
from lumen.__main__ import release_brain, foreign_vram_mb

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
    def boom(req): raise httpx.ConnectError("down")
    async def go():
        async with httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(boom)) as c:
            await release_brain(c, "m")
    asyncio.run(go())

def test_foreign_vram_excludes_ollama_models():
    ps = {"models": [{"name": "qwen3-vl:2b", "size_vram": 2600 * 2**20}]}
    assert foreign_vram_mb(2893, ps) == 293
    assert foreign_vram_mb(100, ps) == 0
```

- [ ] **Step 2: Run to verify they fail**, then implement.

- [ ] **Step 3: Verify manually**

Start `uv run python -m lumen`, wait for "Listening", press Ctrl+C, then run `ollama ps`.
Expected: no model listed within 5 s.

### Task F4: Whisper base fallback for non-English (D3)

**Files:**
- Modify: `lumen/audio.py`, `lumen/__main__.py`
- Test: `tests/test_audio.py`

**Interfaces:**
- Produces:
  - `class WhisperStt(model_dir: Path, language: str, threads: int = 4)` with `transcribe(audio: np.ndarray) -> str`. It uses faster-whisper `WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=threads, num_workers=1)` with `beam_size=1`, `vad_filter=False`, `condition_on_previous_text=False`, `without_timestamps=True` and `language=language`.
  - `make_stt(language: str, models: Path, prof: dict) -> Stt | WhisperStt`. It returns Moonshine for `"en"` and `WhisperStt(models / prof["stt_fallback"], language, prof["threads"]["stt"])` otherwise.

- [ ] **Step 1: Write the failing slow test**

```python
@pytest.mark.slow
def test_make_stt_uses_whisper_for_other_languages(speech_16k):
    stt = make_stt("ur", MODELS, PROFILES["laptop-4gb"])
    assert isinstance(stt, WhisperStt)
    assert isinstance(make_stt("en", MODELS, PROFILES["laptop-4gb"]), Stt)
    en = WhisperStt(MODELS / "whisper-base", "en")
    assert "keys" in en.transcribe(speech_16k("Where did I leave my keys?")).lower()
```

- [ ] **Step 2: Run to verify it fails**, implement it, and use `make_stt` in `run_loop`. Run `uv run pytest -m slow -k make_stt -v`. Expected: PASS.

### Task F5: Prompt wording and turn errors

**Files:**
- Modify: `lumen/brain.py` (`SYSTEM`), `lumen/__main__.py`
- Test: `tests/test_main.py`

**Interfaces:**
- `SYSTEM`: drop the sentence starting "Use the tools when ...". Replace "runs entirely on the user's own laptop" with "runs on the user's own laptop". Change nothing else, so the bench stays comparable.
- Produces: `async def safe_sentences(gen: AsyncIterator[str]) -> AsyncIterator[str]`. It passes sentences through. On any `Exception` (not `CancelledError`), it prints the exception type name to stderr (no transcript) and yields `SORRY = "Sorry, something went wrong with that one."`. `process_utterance` wraps `handle(...)` with it and adds `"error": <type name>` to the turn row.

- [ ] **Step 1: Write the failing test**

```python
from lumen.__main__ import safe_sentences, SORRY

def test_safe_sentences_turns_crash_into_apology():
    async def broken():
        yield "First."
        raise ValueError("bad json")
    async def go():
        return [s async for s in safe_sentences(broken())]
    assert asyncio.run(go()) == ["First.", SORRY]
```

- [ ] **Step 2: Run to verify it fails**, then implement.

- [ ] **Step 3: Check the prompt change didn't cost speed**

Run: `uv run python -m lumen.bench llm`
Expected: for 2B, `first_sentence_ms` p50 stays under 350.

### Task F6: Repo hygiene and final check

- [ ] **Step 1: Add `kernel.errors.txt`, `.kiro/` and `.serena/` to `.gitignore`, and delete `kernel.errors.txt`**

- [ ] **Step 2: Full verification**

Run: `uv run pytest -v && uv run pytest -m slow -v -s`
Expected: all pass. Paste both router accuracy lines into your report.

Run: `uv run python -m lumen.bench voice`
Expected: numbers within 20% of the docs/02 table.

Smoke test: start `uv run python -m lumen`, check that "Listening" appears in under 20 s, wait 30 s idle (CPU under 5%), press Ctrl+C, and confirm `ollama ps` is empty.

- [ ] **Step 3: Report** each finding number (1 to 9) with its fix and evidence. Commit only if the user allows it.

## After this plan

1. The user runs Phase 1 plan Task 9 (50 real recordings, 30 live turns with 3 barge-ins, idle CPU, Wi-Fi off) and fills in docs/02.
2. A fresh private held-out router check runs.
3. The Phase 2 plan (camera on the laptop) is written using the Phase 1 real-mic numbers.
