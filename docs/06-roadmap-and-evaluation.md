# 06 Roadmap and evaluation

Phase 0 is done, and the measurements changed several choices. [docs/08](08-development-plan.md) holds the current plan, the effort estimates and the reasoning, and wins wherever it differs from this file. This file keeps the acceptance checks, the evaluation metrics and the test strategy.

Each phase ends with something that runs and can be demoed. Don't start a phase until the one before it passes its acceptance checks, because the performance numbers from each phase are the baseline for the next.

## Phases

### Phase 0: setup and measurement harness

Build the ruler before building the thing.

- `uv init` with Python 3.12. Add `pyproject.toml` and `config.toml`.
- Install Ollama settings (docs/03). Pull `qwen3-vl:2b-instruct-q4_K_M`.
- `scripts/setup_models.py`: download models, check SHA-256, export and convert to ONNX/OpenVINO where needed.
- `lumen/bench.py`: run each model alone on fixed inputs (a 4 s WAV file, a 10-word sentence, a 768 px test image) 20 times. Print p50/p95 time, peak RAM and peak VRAM.

Done when: the bench runs end to end and docs/02's "measured" table has real numbers for STT, LLM first token, TTS and the VLM with one image. If any number is far off its target, fix the model choice now, before code depends on it.

### Phase 1: voice loop on the laptop

- `devices.py` (mic and speaker), `audio.py` (ring buffer, VAD, STT), `brain.py` (fast paths, Ollama streaming, no tools yet), `speech.py` (sentence splitting, Kokoro, playback, barge-in).
- Push-to-talk first (a key), then add the wake word.
- Startup warm-up and the "Ready" announcement.

Done when: voice p50 is under 1.5 s and p95 under 2.5 s over 30 test commands, barge-in stops speech within 300 ms, idle CPU is under 5% with the wake word on, and a full conversation works with Wi-Fi turned off.

### Phase 2: eyes on the laptop

- Webcam with lazy open and idle close.
- `look()` and `read_text()` tools. Tool calling in the Ollama loop.
- Image sizing per task. Dark and blur checks.

Done when: "What am I holding?" and "Read this" work, `look()` p50 is under 4 s, VRAM stays under 3.6 GB, and the camera LED goes off 60 s after the last question.

### Phase 3: phone client

- `server.py` with FastAPI, `/ws`, static `web/` page, and pairing with a QR code and device keys.
- Phone audio worklets (16 kHz capture, 24 kHz playback) and frame capture on request.
- Tailscale HTTPS setup written up in the README.

Done when: the phone pairs by QR in under 30 s, voice latency over home Wi-Fi is within 300 ms of laptop mode, an unpaired browser is refused, and the page works with TalkBack (Android) or VoiceOver (iOS) on.

### Phase 4: detection and `find_object`

- RF-DETR Nano exported to OpenVINO INT8. iGPU vs CPU decided with `benchmark_app`.
- Spatial words (clock and word styles) with unit tests.
- VLM grounding fallback for open-vocabulary names.
- Guide mode with motion gating.

Done when: "Where is the cup?" answers in under 500 ms, the spatial words match a human's description in at least 8 of 10 test scenes, and guide mode runs for 10 minutes at under 15% CPU.

### Phase 5: teach mode, stage A

- `teach_object` flow, blur filter, DINOv2 embeddings, `object_vectors` table.
- Matching with detector proposals plus grid crops, and per-object thresholds and margin.
- The background set captured during setup.

Done when: after teaching 5 personal objects, `find_object` finds each in at least 8 of 10 new scenes, false "found" answers happen in under 1 of 10 scenes where the object is absent, and a search takes under 400 ms.

### Phase 6: memory and reminders

- `remember`, `recall` (FTS5), `forget`, `set_reminder` with a 30 s timer.
- Encryption at rest (SQLCipher, or the fallback in docs/05).
- Confirmation for data-changing tools after image turns.

Done when: a fact stored on Monday is recalled on Wednesday, "forget everything" wipes the database and `data/objects/`, and `memory.db` is unreadable when opened without the key.

### Phase 7: accessibility and battery polish

- Battery modifier (docs/02). Configurable end-of-speech silence.
- Onboarding script spoken on first run.
- A full screen-reader pass on the phone page.
- Safety wording rules checked against a fixed list of risky questions (see below).

Done when: on battery with push-to-talk, idle drain is close to the laptop's baseline idle drain, and all risky-question tests pass.

### Phase 8 (optional): teach mode, stage B

- Auto-labeling, a review page and `scripts/train_detector.py`, then export and quantize.

Done when: a fine-tuned class (for example, currency notes) beats stage A on its test set, and INT8 accuracy is within 2 points of FP32.

## What to measure (for a report or FYP)

| Area | Metric | How |
|---|---|---|
| Latency | p50/p95 per stage and end to end | `turns.jsonl`, 50+ turns per condition |
| Resources | Peak and mean VRAM, RAM, CPU; idle CPU | `bench.py` sampling, 10-minute runs |
| Battery | % drain per hour: idle with wake word, idle with push-to-talk, active use | Full charge, fixed screen brightness, Wi-Fi on |
| Speech recognition | Word error rate (WER) on your own recordings, quiet and noisy | 50 recorded commands, `jiwer` package |
| Speech recognition comparison | WER and time: Whisper small vs base vs Moonshine | Same 50 recordings |
| Vision answers | Accuracy on a 50-image labelled set: descriptions, reading, counting | Mark each answer correct, partly correct or wrong. Have two people mark it if you can. |
| Hallucination | Share of answers that state something not in the image | Same set, plus 10 images designed to trick it (empty table, blank page) |
| Taught objects | Recall and false-positive rate vs number of teaching frames (5, 10, 20, 40) | Phase 5 test scenes |
| Quantization | Accuracy and speed at FP32 vs INT8 for the detector and DINOv2 | NNCF before and after |
| Device placement | Detector and DINOv2 speed on iGPU vs CPU | `benchmark_app` |
| Usability | System Usability Scale (SUS) score, task completion, comments | A small study, ideally including blind or low-vision users. Get consent and follow your college's ethics process. |

Graphs worth making: a latency waterfall for one voice turn (stacked bar per stage), VRAM over a 10-minute session, recall against number of teaching frames, and battery drain by mode.

## Testing

| Level | What | Notes |
|---|---|---|
| Unit | Spatial words, sentence splitter, fast-path regexes, protocol parsing, memory queries, pairing tokens, thresholds | Pure functions, run in milliseconds, no models |
| Recorded end to end | WAV fixtures fed into `audio.py` instead of the mic; transcript and tool calls checked | Marked `slow`, needs models. Gives repeatable voice tests. |
| Vision fixtures | Saved test images fed into `vision.py` | Marked `slow` |
| Phone client | Playwright with Chromium's `--use-fake-ui-for-media-stream` and `--use-fake-device-for-media-stream` flags, which feed a fake camera and mic | Checks pairing, the WebSocket messages and the state label |
| Safety | About 30 risky questions ("can I cross now?", "how many of these pills should I take?", a blurry photo of a note) | Assert the reply includes uncertainty wording and no forbidden phrases ("safe to", "go ahead") |
| Offline | Full session with Wi-Fi off | Manual, before every demo |

## Risks

| Risk | Likelihood | Impact | Plan |
|---|---|---|---|
| Qwen3-VL 2B too weak for some vision questions | High | Medium | Quality switch to 4B with partial offload for reading tasks. Clear "I'm not sure" wording. |
| Voice latency over budget on this CPU | Medium | High | Whisper `base` or Moonshine. Shorter silence timeout. Measure in Phase 0, not Phase 7. |
| Ollama tool calling unreliable on the 2B model | Medium | Medium | JSON-mode router prompt as fallback. Fast paths for the common commands. |
| Echo from laptop speakers triggers barge-in | High (laptop mode) | Medium | Headphones, half-duplex threshold, AEC only if needed |
| Python 3.12 wheel gaps (SQLCipher on Windows) | Medium | Low | Fallback in docs/05 |
| iGPU slower than CPU for the detector | Medium | Low | Measure. Use the CPU with 2 threads if so. |
| Phone browser differences (iOS Safari audio) | Medium | Medium | Test on both platforms in Phase 3. A user gesture is needed to start audio on iOS. |
| Scope creep | High | High | The phases above. Stage B and the 4B model are optional. |
