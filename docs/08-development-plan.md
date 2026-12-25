# 08 Development plan

This plan is built on measurements taken on the reference laptop (i7-11800H, RTX 3050 Ti 4 GB, 24 GB RAM, Windows 11, on AC power) on 3 December 2026. Every model decision below cites a number from that run. The raw results are in `data/logs/bench.jsonl`. To reproduce them:

```bash
uv run python -m lumen.bench voice
```
```bash
uv run python -m lumen.bench voice-alt
```
```bash
uv run python -m lumen.bench vision
```
```bash
uv run python -m lumen.bench llm
```

Several of the measurements overturned choices made in docs/02 and docs/03 before anything was measured. Those docs have been updated to match. Where this plan and an older doc disagree, this plan wins.

Progress on 25 December 2026: Phase 0 is done, Phases 1 to 6 are built, and Phase 7 is partly built. [docs/06](06-roadmap-and-evaluation.md#what-still-has-to-be-checked-with-real-use) lists what still needs checking with real use. Phases 8 and 9 are optional and planned. The research case for each phase, including the unbuilt ones, is in [docs/09](09-research-foundation.md).

## 1. What was measured

| Component | Setup | Result | Target | Verdict |
|---|---|---|---|---|
| Voice activity (Silero v6) | ONNX Runtime, 1 thread | 0.2 ms per 32 ms frame (0.6% of one core) | cheap | pass |
| Wake word (openWakeWord 0.4) | ONNX, "hey jarvis" stand-in | 3.0 ms per 80 ms frame (3.8% of one core) | cheap | pass |
| Idle listening, real time, 15 s | VAD + wake word | 0.33% of total CPU (VAD alone: 0.04%) | under 5% | pass |
| STT Whisper `small` int8 | CTranslate2, 4 threads | 1.7 to 3.4 s per command, about the same for 1.7 s and 6.9 s clips. WER 2.8%. | under 350 ms | fail |
| STT Whisper `base` int8 | 4 threads | 0.6 to 1.05 s, WER 5.6% | under 350 ms | fail |
| STT Moonshine `base` | ONNX Runtime, 4 threads | 175 ms p50, 186 ms p95, WER 2.8% | under 350 ms | pass |
| STT Moonshine `tiny` | 4 threads | 91 ms p50, WER 11.8% | | too inaccurate |
| TTS Kokoro int8 | ONNX Runtime, 3 threads | first sentence 778 ms, one word about 500 ms, RTF 0.44 | under 250 ms | fail |
| TTS Kokoro fp32 | 3 threads | first sentence 1,062 ms, RTF 0.52 | | slower than int8 |
| TTS Piper (lessac medium) | ONNX Runtime, 3 threads | first sentence 97 ms, one word 28 ms, RTF 0.053 | under 250 ms | pass |
| Brain Qwen3-VL 2B Q4_K_M | Ollama 0.40.19, 4K context, q8 KV cache | 100% on GPU, +2.6 GB VRAM. First token 21 ms with a cached prefix, first sentence 287 ms, 126 tokens/s. | under 600 ms first sentence | pass |
| Brain Qwen3-VL 4B Q4_K_M | same | 50% on GPU (rest on CPU), first sentence 2.0 s, 11.3 tokens/s | | fail |
| Fresh image on 2B | 512 px and 1,024 px JPEG | first token about 850 ms. The image prefill is about 780 ms, and the image costs about 1,060 to 1,250 tokens at both sizes. | | pass |
| Native tool calling | 6 test prompts | 2B picked the right tool 2 of 6 times in every run, 4B 2 or 3 of 6 | reliable | fail |
| JSON-schema router on 2B | 12 test prompts | 8 of 12 right, 182 ms p50 | 90%+ | not enough alone |
| Detector RF-DETR Nano, 384 px | OpenVINO | Intel iGPU 76 ms, CPU (2 threads) 200 ms. iGPU compile 7.7 s cold, 1.3 s from cache. | | iGPU wins |
| DINOv2-small, 16 crops | OpenVINO | iGPU 291 ms, CPU (2 threads) 1,054 ms | | iGPU wins |
| Brain reload | Ollama, model already on disk | 3.3 s load, 136 ms first reply. The first load after installing Ollama took 33.7 s (one-time). | | pass |
| Background load | Edge, IDE and others | 233 to 435 MB of NVIDIA VRAM used by other apps, about 15% CPU | | see D11 |

Caveats are listed in section 6. The biggest one: the WER figures come from clean synthetic speech, so real microphone audio will score worse. It did: 9.5% on 50 real recordings (24 December 2026).

## 2. Decisions

Each decision says what was chosen, the evidence, what was rejected and when to look at it again.

### D1. The brain is Qwen3-VL 2B Instruct, Q4_K_M, fully on the GPU

- Evidence: it fits entirely on the GPU (+2.6 GB VRAM, about 2.9 GB total with other apps), produces the first spoken sentence in 287 ms and generates 126 tokens/s. Image answers start in about 850 ms.
- Rejected: Qwen3-VL 4B. Half of it spills onto the CPU on a 4 GB card, so the first sentence takes 2.0 s and generation runs at 11 tokens/s. That breaks the voice budget on its own. Its descriptions were a little richer, not dramatically better.
- Revisit when: running on a GPU with 8 GB or more (the `gpu-8gb` profile in docs/02 already uses 4B), or if a newer small VLM beats 2B on the Phase 2 vision test set at similar VRAM.

### D2. Requests are routed by rules first, then a JSON-schema LLM call, not by native tool calling

- Evidence: native tool calling picked the right tool in only 2 of 6 cases on 2B (3 of 6 on 4B). The model mostly answered in text instead of calling the tool. A constrained JSON classification (Ollama's `format` with an enum of actions) got 8 of 12 right in 182 ms. Its mistakes were systematic: "where did I leave my keys" became `look`, and "what colour is this shirt" became `read_text`.
- Decision: `router.py` runs keyword rules first (11 at the start, about 40 now) ("where did I leave", "find my", "read", "remember", "in front of me" and so on). Only unmatched text goes to the JSON-schema call. Anything still unclear becomes normal chat.
- Gate: Phase 1 builds a labelled set of 100 or more utterances (half of them written by someone other than the person writing the rules) and requires 90% routing accuracy on it. If the rules plus the fallback miss that, add few-shot examples to the fallback prompt before trying anything bigger.
- Result (25 December 2026): 98.2% on the 109-utterance development set and 95.2% on a second set of 42 (90.5% on 24 December). The rules were adjusted after seeing misses on the second set, so it no longer counts as unseen. A fresh set written by someone else is still needed. Inside the app the JSON fallback takes about 450 ms, not the 182 ms measured alone, which makes it the largest single step in a chat turn. Most of the gap comes from the GPU lowering its clock between turns ([docs/09](09-research-foundation.md#finding-2-benchmarks-miss-the-idle-gpu)). Waking it when speech starts is worth trying before Phase 2.
- Revisit when: a future small model reaches 90% with native tools on the same set. Then delete the rules.

### D3. Speech to text is Moonshine base for English, with Whisper base as the multilingual fallback

- Evidence: Whisper's encoder always processes a 30-second window. Measured times barely changed between a 1.7 s and a 6.9 s clip, so `small` costs 1.7 to 3.4 s for any short command. Moonshine handles variable-length audio. Base ran in 175 ms with the same 2.8% WER as Whisper `small` on the test clips. That's about 10 times faster at equal accuracy.
- Rejected: Whisper `small` (too slow). Moonshine `tiny` (11.8% WER; one word wrong in every eight is too many for commands). Whisper on the GPU (it would need about 1 GB of CUDA libraries and would share the brain's VRAM, while Moonshine already meets the target on the CPU). Trimming whisper.cpp's `audio_ctx` is a known trick, but it hurts accuracy with stock models.
- Real voice (24 December 2026): on 50 recordings from one speaker, Moonshine base had a WER of 9.5% and Whisper base about 9%, with Moonshine 8 times faster. That sits on the 10% line set for Phase 1. Moonshine stays, since switching to Whisper gains nothing. Moonshine v2 is the next candidate to compare on the same recordings.
- Found later (24 December 2026): a long quiet stretch before speech makes Moonshine base return nothing. See docs/02. The pre-roll buffer was cut from 1.5 s to 480 ms, which took a synthetic rehearsal from 18 of 33 turns answered to 33 of 33.
- Fallback: this Moonshine model is English-only. For Urdu, Hindi or Arabic, the `language` setting switches to Whisper `base` int8 (0.6 to 1.05 s). That's slower, but it works. Whisper loads only when that setting asks for it.
- Revisit when: Moonshine v2 streaming models (package `moonshine-voice`) settle their Python API. They stream partial text during speech, which could remove the STT step from the latency budget almost entirely.

### D4. Text to speech is Piper by default, with Kokoro as an opt-in "natural voice"

- Evidence: Piper produced a first sentence in 97 ms (RTF 0.053). Kokoro int8 took 778 ms. Splitting Kokoro's time showed the phonemizer costs about 0 ms and the model itself has a floor of about 500 ms even for one word, so no caching of phonemes can fix it. The fp32 Kokoro model was slower still (1,062 ms).
- Kokoro sounds noticeably more natural, so it stays available. With Kokoro chosen, the voice budget becomes about 1.5 s instead of about 0.9 s. To hide part of that, pre-synthesize a few short openers ("Sure.", "Okay.", "Let me look.") at startup and play one while the real first sentence renders.
- Licensing: the `piper-tts` package is GPL-3.0 (piper1-gpl). The bundled `lessac` voice was trained on the Blizzard 2013 dataset, which is limited to non-commercial use. Both are fine for coursework. See D14 for what that means if the project is ever distributed.
- British voices (24 December 2026): `en_GB-vctk-medium` (CC BY 4.0) and `en_GB-northern_english_male-medium` (CC BY-SA 4.0) are installed, as fast as lessac, and usable commercially. Cloning a real actor's voice, such as the one used for JARVIS in the films, is out of scope: it would use someone's voice without consent.
- Revisit when: one of those is chosen as the default (needed before any commercial release), or Kokoro gets a smaller or faster export.

### D5. Silero VAD v6 and openWakeWord stay as planned

- Evidence: idle listening with both running in real time cost 0.33% of total CPU, far under the 5% limit. VAD alone was 0.04%.
- Silero v6 is taken from the copy bundled inside `faster-whisper`, which is kept anyway for the multilingual fallback, so it needs no extra download.
- `uv` resolved openWakeWord to version 0.4.0 (old API). Phase 1 checks why the newer release isn't picked and pins whichever works on Windows with ONNX.
- The "hey jarvis" model was a stand-in. "Hey Lumen" now works without a model of its own (D21). The bundled models are CC BY-NC-SA, which is fine for coursework only.

### D6. The object detector is RF-DETR Nano on the Intel iGPU through OpenVINO

- Evidence: 76 ms on the iGPU against 200 ms on two CPU cores. That's 2.6 times faster, and it keeps CPU cores free for speech.
- RF-DETR Nano is Apache 2.0, while YOLO26 is AGPL-3.0. With measured speed already well inside the budget, there's no reason to take on the AGPL.
- INT8 quantization with NNCF was planned for Phase 4 and hasn't been done. It must be measured for accuracy before it's kept.

### D7. DINOv2-small also runs on the iGPU, with at most 32 crops per search

- Evidence: 16 crops took 291 ms on the iGPU and 1,054 ms on the CPU. A taught-object search is then about 76 ms (detector) plus 291 ms (embeddings), about 370 ms, which fits the 400 ms target. The grid in docs/04 (13 crops plus detector boxes) was to be capped at 16 candidates to stay inside it. In simulation that found too few objects, so the code uses the detector's own outlines, up to 32, and a search takes about 1 s (docs/04).
- The detector and DINOv2 share the iGPU but never run at the same moment (detector first, then embeddings), so they don't compete.

### D8. Clients send 640 px frames

- Evidence: the image cost the same number of tokens (about 1,060 to 1,250) at 512 px and 1,024 px. Ollama resizes images itself, so sending more pixels buys nothing. A 512 px JPEG was 43 KB and a 1,024 px one 153 KB.
- Decision: 640 px on the long side, JPEG quality 80. That's small to send, cheap to decode, and enough for text, which the VLM reads after its own resize either way. For full pages, RapidOCR at a higher resolution stays the plan (docs/04).
- This corrects docs/03, which said image size was the biggest VLM cost. For Qwen3-VL in Ollama it isn't. The fixed cost is about 780 ms of image prefill whatever size you send.

### D9. The OpenVINO model cache is always on, and vision models compile in the background at startup

- Evidence: the iGPU compile takes 7.7 s cold and 1.3 s from the cache. DINOv2 takes 5.1 s cold and 1.9 s cached.
- Decision: set `CACHE_DIR` to `data/models/ov-cache` everywhere. Once the voice models are ready, compile the vision models in a background thread, so the first "find my keys" doesn't pay a compile. Idle unloading (docs/03) still applies, and a reload from the cache costs 1 to 2 s.

### D10. Ollama 0.40 or newer, run as a background service

- Evidence: Ollama 0.19.0 refused to pull Qwen3-VL ("requires a newer version"). After the update to 0.40.19 it worked. The old desktop app was also holding 4.7 GB of RAM. After the update it uses 68 MB.
- Settings: `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` were already set on this laptop. Add `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1` and `OLLAMA_KEEP_ALIVE=-1` (docs/03).
- The setup script checks the Ollama version and stops with a clear message if it's older than 0.40.

### D11. Keep other apps off the NVIDIA GPU

- Evidence: even with no model loaded, Edge and the Antigravity IDE held 233 to 435 MB of VRAM. That comes straight out of the 3.6 GB budget.
- Decision: in Windows Settings, under System > Display > Graphics, set browsers and IDEs to "Power saving" (the Intel iGPU). That's a one-time user step, documented in the README. The hub warns at startup if more than 500 MB of VRAM is already in use before the brain loads.

### D12. Python 3.12 with uv; PyTorch only in the `export` dependency group

- Evidence: everything installed cleanly on 3.12, including CPU-only PyTorch 2.15 for export. The runtime path needs no PyTorch: ONNX Runtime, OpenVINO and Ollama cover it.
- The DINOv2 export uses PyTorch's classic ONNX exporter (`dynamo=False`) to avoid an extra `onnxscript` dependency. If a future PyTorch removes the classic exporter, add `onnxscript` to the `export` group.

### D13. Spare VRAM stays as headroom

- About 700 MB of VRAM is free under the 3.6 GB limit while the brain is loaded. It's tempting to fill it, with Whisper on CUDA or Kokoro on CUDA. Don't. The measured CPU paths already meet their targets, the CUDA runtime libraries add about 1 GB of downloads, and other apps' VRAM use moves around (233 to 435 MB measured). The headroom is what stops the brain from spilling to the CPU when a browser grabs memory.

### D14. Licensing

| Part | License | Effect |
|---|---|---|
| Qwen3-VL | Apache 2.0 | none |
| Moonshine tiny/base | MIT | none |
| RF-DETR Nano, DINOv2 | Apache 2.0 | none |
| Piper (`piper-tts`), plus phonemizer and espeak-ng | GPL-3.0-or-later | If the app is distributed with them, the whole must be GPL-3.0 compatible. Lumen itself is GPL-3.0-or-later. |
| Piper `lessac` voice | Blizzard 2013 data, research use only | Fine for coursework. Swap it for a voice whose MODEL_CARD lists CC BY or public-domain data before any public release. |
| openWakeWord bundled models | CC BY-NC-SA 4.0 | "Hey Lumen" works without them (D21). Leave them out of a commercial release. |
| Kokoro (optional) | Apache 2.0 | none |

Decision: the repository is licensed under GPL-3.0-or-later, done on 24 December 2026 when it was published on GitHub. That covers the code. The `lessac` voice and the bundled wake words still can't be used commercially under any license Lumen picks, so they need replacing before a commercial or bundled release. The full list, including planned components, is in [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md).

### D15. Battery mode is a hypothesis until measured

docs/02 assumed the wake word was the main idle cost and turned it off on battery. The measurement says the wake word adds only about 0.3% CPU. That doesn't settle battery life, though. A detector running 31 times a second also stops the CPU from reaching its deepest sleep states, and that matters more for battery life than average CPU %. The plan was to measure real drain per hour with the wake word on and off, and keep the battery rule only if the difference is worth it. The tool exists, but the reference laptop's battery is too worn for a fair number, so the rule stays undecided and the wake words stay on.

### D16. Working method

- `git init` happens in Phase 1, task 0. One branch per phase, one commit per task.
- Each phase gets its own implementation plan in `docs/superpowers/plans/`, written when the phase starts, using the previous phase's real numbers. The Phase 1 plan is already written: [2026-12-03-phase1-voice-loop.md](superpowers/plans/2026-12-03-phase1-voice-loop.md).
- Every phase ends with the bench run. Its numbers go into the docs/02 measured table, and any regression past a limit in AGENTS.md blocks the phase.

### D17. Optional API model providers (added on request, 3 December 2026)

- Decision: the brain (chat, vision and the router fallback) can use either local Ollama, which stays the default, or any API that speaks the OpenAI Chat Completions format. That one format covers OpenAI, Google Gemini and Anthropic through their OpenAI-compatible endpoints, OpenRouter, Groq, Mistral and Together, and local servers such as LM Studio, the llama.cpp server and vLLM. The code therefore has exactly two backends: native Ollama and "OpenAI-compatible". No vendor SDKs, just `httpx`.
- Why two and not one: Ollama also has an OpenAI-compatible endpoint, but the native API is what was measured, and it accepts `keep_alive` per request, which battery mode needs (docs/02). The second backend is about 60 lines: a different request body and a different stream parser.
- Why at all: a 4 GB GPU tops out at a 2B VLM. Users on weaker machines, or who want a stronger model for hard reading or reasoning, get a choice. It also lets the project compare local and cloud quality in the report.
- Privacy rules. These are the price of the option and aren't negotiable:
  1. Off by default. With the default `config.toml` nothing leaves the machine, and the offline acceptance test still has to pass.
  2. Choosing a cloud provider takes a config change. The window and the console name the provider. A one-time spoken confirmation is still planned.
  3. Images and stored memory are never sent to a cloud provider unless `cloud_images = true` or `cloud_memory = true`. With `cloud_images` off, the setup is hybrid: chat goes to the cloud and every camera question still uses local Qwen3-VL.
  4. API keys come only from an environment variable named in the config, or from Windows Credential Manager through `keyring`. Never from `config.toml`, never into logs.
  5. Non-local base URLs must be `https://`.
  6. The page always shows when an online model answers.
  7. If a cloud call fails or times out (3 s to the first token), that turn falls back to local Ollama, and Lumen says so once.
- Budgets: the same latency limits apply. `bench llm-api` (Phase 1, task 5b) measures the configured provider the same way as `bench llm`. A cloud first token includes the network round trip, so the Health page shows the measured time against the goal.
- Cost: the app reads the `usage` token counts the API returns. Showing them to the user isn't built. No prices are hardcoded, because they change.
- Structured output: the router's fallback always runs on the local model, so no provider needs to support schemas.
- Not in this change: API speech-to-text and text-to-speech. Several providers offer OpenAI-style `/v1/audio/transcriptions` and `/v1/audio/speech`, so the same pattern would work. That's optional Phase 9 work, under the same privacy rules.
- Revisit when: a provider needs something outside Chat Completions that measurably helps (for example vendor-specific prompt caching). Add it then, not before.

### D18. No library may report home (25 December 2026)

A crash report during testing listed a thread that wasn't Lumen's: OpenVINO's usage reporting. It had sent a message to Google Analytics on every start (docs/05). Decision: leave that package out through `override-dependencies`, switch off reporting in every library before it loads, and test for outside connections. When adding a package, search it for "telemetry" and "analytics" first.

### D19. One vision model compiles at a time (25 December 2026)

The same crash report showed both vision models inside the Intel graphics driver at the same moment. It happened once, while a second copy of Lumen was starting. About 100 more starts in different combinations didn't repeat it, so the cause isn't proven. Compiling them one after the other costs a fraction of a second in the background, so Lumen now does that. If it crashes there again, this wasn't the reason.

### D20. A dashboard in a browser window, not a desktop toolkit (25 December 2026)

Lumen needed a terminal to start, pair a phone, change most settings and see why something failed. Most of the people it's meant for won't do that.

- Decision: a local page in an Edge or Chrome app window, opened by a desktop icon. The server, the security headers and the skills to build it were already here, so it adds no dependency. Browsers also bring zoom, high contrast and screen reader support, which a toolkit such as Tk doesn't do well.
- Cost, measured: the window uses about 35 MB of graphics memory and 640 MB of RAM. It's asked to stay off the NVIDIA card, and mostly does. App, Ollama and window together are about 3.5 GB of RAM, against a limit of 6 GB.
- The phone page stays separate. It is a microphone and camera, and it must not be able to delete notes or change settings.
- Laptop and phone switch by themselves. The earlier version had to be restarted with a different option.
- Lumen starts Ollama when it isn't running. On the day this was decided, the Ollama app had closed its own server during a failed update, and nothing on screen said so.
- Closing the window closes Lumen. A program that keeps a microphone open without anything on screen would be the wrong default here.
- Left out: an icon next to the clock, starting with Windows, and an installer. Add them if people ask.

### D21. "Hey Lumen" is found in the transcript, not by a trained detector (25 December 2026)

The plan was to train a detector, which takes several GB of audio and hours of GPU time. Instead, when someone speaks nearby, Lumen transcribes the finished utterance with Moonshine, which is already loaded, and checks whether a sentence starts with "hey Lumen". Anything else is dropped.

- For: nothing to download or train, no non-commercial model, and the first word of the question can't be cut off, because the whole sentence is there.
- Against: speech that isn't meant for Lumen is turned into text for a moment (docs/05), it costs about 1.8% of the processor while people talk nonstop, and it can't interrupt Lumen while it speaks. "Hey Jarvis", the lamp and Enter still do that.
- Measured with eight synthetic voices: 66 of 72 noticed. No false alarm in 80 similar-sounding sentences or in 50 real recordings. One group of voices and sentences was kept apart while writing the rule: 39 of 40 on its first run, with one false alarm, the name Halima, which was then excluded.
- Revisit if real voices do worse, or if transcribing nearby speech bothers people.

### D22. Lumen says what it can't do (25 December 2026)

See docs/09, Finding 10. Known requests it can't fulfil get a fixed answer from a rule. For the rest, the system prompt says what the model can't do, and a filter replaces any reply to a command that claims it was done. Emergencies and "nearest hospital" never reach the model.

## 3. Budgets rebuilt from measurements

### Voice turn (stop talking to first audio)

| Step | Measured | Notes |
|---|---|---|
| End-of-speech silence | 300 ms | a setting, not a measurement |
| Moonshine base | 175 ms | |
| Routing by rules | about 0 ms | JSON fallback adds 182 ms when the rules don't match |
| Brain first sentence | 287 ms | with the cached system prompt |
| Piper first sentence | 97 ms | Kokoro: 778 ms |
| Total | about 860 ms (1,040 ms with the fallback router) | target 1.5 s. With Kokoro: about 1.54 s, so use openers (D4). |

Measured in the running app on 24 December 2026 (synthetic voice, 27 turns): median 541 ms for the 16 turns the rules handled, which need no LLM, and 1,267 ms for the 9 chat turns. Chat is slower than the 1,040 ms estimate mainly because the fallback router takes about 450 ms in the app.

### Vision turn ("what's in front of me?")

| Step | Measured or estimated | Notes |
|---|---|---|
| End-of-speech + STT | 475 ms | measured |
| Get a frame | 100 to 250 ms | estimate; webcam already open, or phone over Wi-Fi |
| Image prefill + first token | about 850 ms | measured, fresh image |
| Rest of first sentence | about 250 ms | estimated from 126 tokens/s |
| Piper | 97 ms | measured |
| Total | about 1.8 to 1.9 s | target 4 s |

### find_object (taught object)

End-of-speech + STT 475 ms, frame 100 to 250 ms, detector 76 ms, 16 embeddings 291 ms, spatial words about 1 ms, Piper 97 ms: about 1.0 to 1.2 s.

### Resources

| Resource | Estimate from measurements | Limit |
|---|---|---|
| VRAM | about 2.9 GB peak, including about 0.3 GB of other apps | 3.6 GB |
| Hub RAM | Measured without vision models: 0.9 GB idle, 1.2 GB peak. Earlier estimate: Moonshine about 0.2 GB, Piper about 0.1 GB, VAD and wake word about 0.05 GB, detector + DINOv2 on OpenVINO about 0.35 GB, Python and libraries about 0.3 GB: about 1 GB | 6 GB with Ollama |
| Ollama RAM | 0.8 GB measured with the 2B model loaded (24 December 2026) | |
| Idle CPU | 0.33% | 5% |

## 4. Phases

Effort is in focused working days of about 6 hours, as a rough guide. It assumes one developer.

```mermaid
flowchart LR
    P0["P0 Measure<br/>(done)"] --> P1["P1 Voice loop"] --> P2["P2 Eyes (laptop)"] --> P3["P3 Phone client"]
    P3 --> P4["P4 Detection"] --> P5["P5 Teach mode"]
    P1 --> P6["P6 Memory"]
    P5 --> P7["P7 Accessibility + battery"]
    P6 --> P7
    P7 --> P8["P8 Fine-tuning (optional)"]
```

### Order, and why

- Voice comes first because every other feature is reached by voice, and it's the most latency-sensitive part. If the voice loop isn't fast, nothing built on top can be.
- Eyes come next, on the laptop webcam, before the phone. That tests the VLM path without the network as an extra variable.
- The phone comes before detection, because detection thresholds and spatial words depend on the camera's field of view. The phone's main camera is what accessibility users will point at things, so tune on that.
- Memory depends only on the voice loop, so it can be done any time after Phase 1. It's a good task for a week with less time.

### Phase 0: measurement harness (done)

Delivered: `pyproject.toml` (Python 3.12, uv), `scripts/setup_models.py` (downloads with pinned SHA-256), `scripts/export_vision.py`, `lumen/bench.py` (voice, voice-alt, vision and llm groups), and the measurements above.

Left over, folded into Phase 1 task 0: pin the Moonshine and Piper model files in `setup_models.py` (Moonshine currently downloads through its package from Hugging Face), add the Ollama version check, and run `git init`.

### Phase 1: voice loop on the laptop (6 to 8 days, built, speed passed with a real voice)

Detailed tasks are in the [Phase 1 implementation plan](superpowers/plans/2026-12-03-phase1-voice-loop.md). In summary: config and profiles, VAD endpointing with a pre-roll buffer, Moonshine STT, the router (D2) with its labelled test set, Ollama streaming with sentence splitting, the optional OpenAI-compatible API provider with local fallback (D17), Piper TTS with a playback queue, barge-in, laptop audio devices, push-to-talk on Enter, the wake word, turn logging and startup warm-up.

Exit criteria:

- Voice p50 under 1.5 s and p95 under 2.5 s over 30 spoken commands, read from `turns.jsonl`
- Routing accuracy 90% or more on the labelled set
- Barge-in stops audio within 300 ms (Enter or wake word on speakers, talking over it on headphones; see docs/09, Finding 5)
- Idle CPU under 5% with the wake word on
- WER measured on 50 real recordings of your own voice (not synthetic), and recorded in docs/02
- A full conversation works with Wi-Fi off

Main risk: real-microphone WER is much worse than the synthetic 2.8%. If Moonshine base goes over about 10% WER on real recordings, compare Whisper `base` and the Moonshine v2 streaming models on the same recordings before moving on.

### Phase 2: eyes on the laptop (3 days)

Work: webcam open and close lifecycle, 640 px JPEG frames (D8), the `look` and `read_text` handlers, dark and blur checks before the VLM, a fixed vision prompt with uncertainty wording, and a 50-image test set with expected answers.

Exit: `look` p50 under 4 s (the estimate is about 1.9 s), VRAM peak under 3.6 GB, and the camera LED off 60 s after the last question. Also mark VLM answers on the 50-image set and record the accuracy and hallucination rate.

### Phase 3: phone client (5 to 6 days)

Work (built with Starlette, the library under FastAPI, since nothing else was needed): `/ws`, the static page, the mic AudioWorklet at 16 kHz, a playback worklet that takes the TTS sample rate from the hub (Piper is 22,050 Hz, Kokoro 24,000 Hz), frame capture on request, QR pairing with device keys, and Tailscale HTTPS. Test on Android Chrome and iOS Safari. iOS needs a user tap before it will play audio.

Exit: as in docs/06. Also, voice latency over Wi-Fi must be within 300 ms of laptop mode.

### Phase 4: detection and `find_object` (4 days)

Work: the RF-DETR Nano OpenVINO pipeline on the iGPU with the cache (D6, D9), decoding its outputs into labelled boxes, spatial words (clock and word styles) with unit tests, the VLM grounding fallback that parses `bbox_2d` coordinates on a 0 to 1000 scale, guide mode with motion gating, and an NNCF INT8 trial.

Exit: "where is the cup" in under 500 ms after STT, and spatial words matching a human in 8 of 10 scenes. INT8 is kept only if mAP on your own 50 labelled frames drops by less than 2 points.

### Phase 5: teach mode, stage A (4 days)

Work: the capture flow, the blur filter, DINOv2 on the iGPU, the `object_vectors` table, the background set, matching with a cap of 16 crops (D7), and per-object thresholds.

Exit: as in docs/06. Also, the search itself (frame to answer, without STT) takes under 400 ms.

### Phase 6: memory and reminders (3 days)

Work: SQLite with FTS5, the `remember`, `recall`, `forget` and reminder handlers, reading every fact back before saving it (3 of 7 real spoken facts were transcribed with a wrong word, docs/09 Finding 4), confirmation for data-changing actions after image turns, and encryption at rest. Check first that the `sqlcipher3` Windows wheels work on Python 3.12; if not, use the documented fallback.

Exit: as in docs/06.

### Phase 7: accessibility, battery and polish (4 days, partly built)

Work: a "hey Lumen" wake word, configurable end-of-speech silence, the spoken onboarding script, a screen-reader pass on the phone page, the safety phrase tests, and the battery drain measurement that decides D15. Optionally offer the Kokoro voice with openers.

State on 25 December 2026:

| Part | State |
|---|---|
| Adjustable end-of-speech silence | built (`end_silence_ms`) |
| Spoken introduction on the first run, and on "What can you do?" | built |
| Battery mode | built, except for the wake word rule |
| Battery drain | tool built, not measured. The reference laptop's battery is worn, so its numbers wouldn't mean much. |
| Safety questions | built, 30 with the real model |
| Dashboard, so that no terminal is needed | built (D20) |
| Page accessibility | structure, contrast and text conversation done. A person still has to try it with TalkBack and VoiceOver. |
| "Hey Lumen" wake word | built without training (D21), not yet tried with real voices |
| Natural voice option (Kokoro) | not started, optional |
| Usability session | not started, needs at least three people and your college's approval |

Exit: battery drain measured for each mode and the battery rule decided from the numbers, all safety tests passing, and a usability session with at least three people.

### Phase 8: teach mode, stage B (optional, 5 days)

As in docs/04. Training runs overnight with Ollama stopped, because training needs the GPU.

### Phase 9: API speech providers (optional, 2 days)

OpenAI-style speech-to-text and text-to-speech endpoints as alternatives to Moonshine and Piper, under the D17 privacy rules (audio is personal data, so it's off by default and needs explicit consent).

Total: about 34 to 41 working days for Phases 1 to 7 (Phase 1 includes the API brain provider), plus 5 for Phase 8 and 2 for Phase 9.

## 5. Testing and measurement in every phase

- Unit tests (pytest, run in milliseconds, no models) for every pure function: endpointing, routing rules, sentence splitting, spatial words, protocol parsing, memory queries.
- Tests marked `slow` use the real models with fixed WAV and image fixtures. Run them before finishing a phase.
- The bench runs at the end of every phase, and its numbers go into docs/02.
- Real-user data (your own recordings and photos) live in `data/testsets/`, which is gitignored, because they're personal.

## 6. Caveats on these measurements

- STT accuracy was measured on Kokoro-generated speech: clean, synthetic, with no room noise or accent. Real WER will be higher for every model. The ranking (Moonshine base close to Whisper small, tiny far behind) is more trustworthy than the absolute numbers. Phase 1 re-measures with real recordings.
- Sample sizes are small (n = 12 for STT, 10 for TTS, 3 to 6 for the brain), so p95 is effectively the maximum.
- Background apps were running (about 15% CPU), the same as during real use. Numbers may be a little better on a clean system.
- The router and tool tests used 6 and 12 prompts. They show the direction (native tools unreliable on 2B), not a precise accuracy.
- Moonshine's load time (9 to 12 s) included Hugging Face cache lookups. Loading from a local folder should be faster; Phase 1 measures it.
- All runs were on AC power with Windows' Balanced plan. There are no battery numbers (D15).

## 7. Sources

- Whisper's fixed 30-second window and `audio_ctx`: [whisper.cpp issue #1855](https://github.com/ggml-org/whisper.cpp/issues/1855), [faster-whisper discussion #837](https://github.com/SYSTRAN/faster-whisper/discussions/837)
- Moonshine: [models and license](https://huggingface.co/UsefulSensors/moonshine-tiny), [Moonshine v2 paper](https://arxiv.org/abs/2602.12241), [moonshine-voice on PyPI](https://pypi.org/project/moonshine-voice/0.0.48/)
- Piper voice licensing: [lessac medium MODEL_CARD](https://huggingface.co/rhasspy/piper-voices/blob/856d185c267ad13c45e707792c8c6fbf5fac01d9/en/en_US/lessac/medium/MODEL_CARD), [Piper licensing discussion #271](https://github.com/rhasspy/piper/discussions/271), [non-commercial note](https://huggingface.co/cchiou-amba/Piper)
- Qwen3-VL grounding format: [DeepWiki: spatial understanding](https://deepwiki.com/QwenLM/Qwen3-VL/5.2-spatial-understanding-and-2d-grounding), [Qwen3-VL technical report](https://arxiv.org/pdf/2511.21631)
- Windows per-app GPU preference: [Microsoft DirectX blog](https://devblogs.microsoft.com/directx/navigating-the-redesigned-graphics-settings-page), [Pureinfotech guide](https://pureinfotech.com/set-default-gpu-apps-windows-11/)
- Papers, standards and official project pages: [docs/10](10-references.md). Practical web sources for models and runtimes: docs/07.
