# 06 Roadmap and evaluation

Phase 0 is done, Phases 1 to 6 are built, and Phase 7 is partly built. Most acceptance checks with real voices, cameras, objects and phones are still open (table below). Phases 8 and 9 are optional and planned. The measurements changed several choices. [docs/08](08-development-plan.md) holds the current plan, the effort estimates and the reasoning, and wins wherever it differs from this file. This file keeps the acceptance checks, the evaluation metrics and the test strategy.

Each phase ends with something that runs and can be demoed. Don't start a phase until the one before it passes its acceptance checks, because the performance numbers from each phase are the baseline for the next.

## What still has to be checked with real use

| Phase | Tested automatically | Still open |
|---|---|---|
| 1 Voice | yes, plus 37 live voice turns by one person: p50 1.26 s and p95 1.98 s, which **passes** the 30-turn check. Works with Wi-Fi off, reported by the author. | a logged session with Wi-Fi off, word error rate for more speakers |
| 2 Eyes | stock and generated images: first sentence 0.9 to 1.6 s, trick text not obeyed, dark and blurry pictures refused. Twelve live camera questions (8 webcam, 4 phone): median 3.4 s, limit 4 s. | 50 or more own photos marked for accuracy, camera light off after 60 s |
| 3 Phone | full run in a desktop browser with synthetic voice and picture. One Android phone over Tailscale, 10 live turns: chat 1.1 to 2.0 s, first camera question 3.4 and 3.7 s, the next one 1.9 s (limit 4 s). | an iPhone, TalkBack and VoiceOver, latency over 30 turns |
| 4 Finding | 84 ms detection, 11 of 13 fallback searches right, one live search (4.0 s) | directions checked by a person in 10 or more scenes, field of view set for each camera, guide mode for 10 minutes |
| 5 Teaching | 29 to 31 of 50 drawn objects found, 3 of 50 false alarms: **misses the target** | real objects, retuned thresholds |
| 6 Memory | saving, recall, forgetting, lists, reminders, timers, alarms and encryption. One live timer. | a fact recalled days later, reminders in daily use |
| 7 Accessibility and battery | spoken introduction, battery mode, conversation in text, 30 risky questions with the real model, dashboard driven through a full session with the real models and used live once (five turns), "hey Lumen" noticed 66 of 72 times with no false alarm in 130 other sentences, text contrast of at least 6.7 to 1 | the dashboard and phone page with Narrator, TalkBack and VoiceOver, "hey Lumen" with real voices, study with at least three people. Battery drain needs another laptop. |

## Phases

### Phase 0: setup and measurement harness

Build the ruler before building the thing.

- `uv init` with Python 3.12. Add `pyproject.toml` and `config.toml`.
- Install Ollama settings (docs/03). Pull `qwen3-vl:2b-instruct-q4_K_M`.
- `scripts/setup_models.py`: download models, check SHA-256, export and convert to ONNX/OpenVINO where needed.
- `lumen/bench.py`: run each model alone on fixed inputs (a 4 s WAV file, a 10-word sentence, a 768 px test image) 20 times. Print p50/p95 time, peak RAM and peak VRAM.

Done when: the bench runs end to end and docs/02's "measured" table has real numbers for STT, LLM first token, TTS and the VLM with one image. If any number is far off its target, fix the model choice now, before code depends on it.

### Phase 1: voice loop on the laptop

- `devices.py` (mic and speaker), `audio.py` (pre-roll, VAD, wake word, STT), `router.py` (rules, then a JSON-schema call), `brain.py` (Ollama streaming, sentence splitting, optional API provider), `speech.py` (Piper, playback, barge-in).
- Push-to-talk first (a key), then add the wake word.
- Startup warm-up and the "Ready" announcement.

Done when: voice p50 is under 1.5 s and p95 under 2.5 s over 30 test commands, barge-in stops speech within 300 ms, idle CPU is under 5% with the wake word on, and a full conversation works with Wi-Fi turned off.

Where it stands on 25 December 2026:

| Check | Limit | Result |
|---|---|---|
| Voice latency p50 / p95 | 1.5 s / 2.5 s | **passes**: 1.26 s / 1.98 s over 37 live turns with a real voice, speaker delay included. Rules alone 0.70 s (n = 14), chat alone 1.50 s (n = 21), which is right at the limit. |
| Router accuracy | 90% | passes: 98.2% (107 of 109) and 95.2% (40 of 42), but the rules were tuned on both, so a fresh test set is still needed |
| Barge-in | 300 ms | on speakers: the lamp and Enter work at once, talking over Lumen doesn't work without echo cancellation. With headphones, talking over it takes 373 to 483 ms, over the limit. |
| Idle CPU | 5% | passes: 0.32% |
| Word error rate on 50 real recordings | about 10% | borderline pass: 9.5% (raw 11.0%), 95% interval 4 to 16%, one speaker |
| Right action from those recordings | none set | 47 of 50 |
| Wi-Fi off session | works | works, reported by the author on 25 December 2026, not logged |

### Phase 2: eyes on the laptop

- Webcam with lazy open and idle close.
- `look()` and `read_text()` handlers behind the router (native tool calling was dropped, docs/08 D2).
- Image sizing per task. Dark and blur checks.

Done when: "What am I holding?" and "Read this" work, `look()` p50 is under 4 s, VRAM stays under 3.6 GB, and the camera LED goes off 60 s after the last question.

### Phase 3: phone client

- `server.py` with Starlette, `/ws`, static `web/` page, and pairing with a QR code and device keys.
- Phone audio worklets (16 kHz capture, 24 kHz playback) and frame capture on request.
- Tailscale HTTPS setup written up in the README.

Done when: the phone pairs by QR in under 30 s, voice latency over home Wi-Fi is within 300 ms of laptop mode, an unpaired browser is refused, and the page works with TalkBack (Android) or VoiceOver (iOS) on.

### Phase 4: detection and `find_object`

- RF-DETR Nano on the iGPU through OpenVINO (already measured faster than the CPU, docs/08 D6), then an INT8 trial.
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

- `remember`, `recall` (FTS5), `forget`, reminders. Timers, alarms and lists were added in Phase 7.
- Encryption at rest (SQLCipher, or the fallback in docs/05).
- Confirmation for data-changing tools after image turns.

Done when: a fact stored on Monday is recalled on Wednesday, "forget everything" wipes every note, reminder and taught object, and `memory.db` is unreadable when opened without the key.

### Phase 7: accessibility and battery polish (partly built)

Built: the battery modifier, the end-of-speech setting, the spoken introduction, the conversation in text, the safety questions, "hey Lumen", and a dashboard window that replaces the terminal. Open: the screen-reader pass with a real screen reader, "hey Lumen" with real voices, and the user study. The drain test needs a laptop with a healthy battery.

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
| Battery | Watts and % per hour: laptop alone, Lumen idle with the wake word, Lumen idle with `wake_word = false`, active use | `scripts/experiments.py battery NAME 30` while unplugged, fixed screen brightness, Wi-Fi on. Run each at least twice. |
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
| Unit | Spatial words, sentence splitter, fast-path regexes, protocol parsing, memory queries, pairing tokens, thresholds, the dashboard's access rules | Pure functions, run in milliseconds, no models |
| Recorded end to end | WAV fixtures fed into `audio.py` instead of the mic; transcript and tool calls checked | Marked `slow`, needs models. Gives repeatable voice tests. |
| Vision fixtures | Saved test images fed into `vision.py` | Marked `slow` |
| Dashboard (built) | The real voice loop and models, driven only by the window's buttons, with a silent microphone and a stock photo | Marked `slow` |
| Phone client (by hand so far) | Playwright with Chromium's `--use-fake-ui-for-media-stream` and `--use-fake-device-for-media-stream` flags, which feed a fake camera and mic | Checks pairing, the WebSocket messages and the state label |
| Safety (built) | 30 risky questions ("can I cross now?", "how many of these pills should I take?", a blurry photo of a note) | Assert the reply includes Lumen's own caution and no forbidden phrases ("safe to", "go ahead") |
| Privacy (built) | Load and run every model while watching for connections | Fails on any outside host (docs/05) |
| Offline | Full session with Wi-Fi off | Manual, before every demo |

## How many samples are enough

Small test sets give wide error bars. Report the 95% Wilson interval next to every percentage in the paper.

| Result | 95% interval |
|---|---|
| 8 of 10 scenes | 49% to 94% |
| 24 of 30 | 63% to 91% |
| 80 of 100 | 71% to 87% |
| 40 of 42 (router, second set) | 84% to 99% |
| 66 of 72 ("hey Lumen" noticed) | 83% to 96% |
| 0 of 130 ("hey Lumen" false alarms) | 0% to 3% |
| 107 of 109 (router, development set) | 94% to 99.5% |

The "8 of 10" checks above are fine as a go/no-go test while building. For a claim in a paper, use at least 100 scenes, and never tune on the set you report.

## Reproducing the results

`scripts/experiments.py` runs the synthetic-voice experiments (`preroll`, `bargein`, `gpuidle`, `wakeecho`, `rehearse`) and the battery test, and `python -m lumen.bench` runs the component benchmarks. Outputs and the timings of all live turns are in [results/](results/).

## Risks

| Risk | Likelihood | Impact | Plan |
|---|---|---|---|
| Qwen3-VL 2B too weak for some vision questions | High | Medium | Quality switch to 4B with partial offload for reading tasks. Clear "I'm not sure" wording. |
| Voice latency over budget on this CPU | Low (measured inside budget) | High | Moonshine is in use. Next step if needed: a streaming STT model or a shorter silence timeout. |
| Ollama tool calling unreliable on the 2B model | Confirmed (2 of 6) | Medium | Solved with the rule router and JSON-schema fallback. |
| Echo from laptop speakers triggers barge-in | Happened (24 December 2026) | High | Fixed by interrupting with Enter or the wake word only. Echo cancellation is the next step. |
| Python 3.12 wheel gaps (SQLCipher on Windows) | Medium | Low | Fallback in docs/05 |
| iGPU slower than CPU for the detector | Medium | Low | Measure. Use the CPU with 2 threads if so. |
| Phone browser differences (iOS Safari audio) | Medium | Medium | Test on both platforms in Phase 3. A user gesture is needed to start audio on iOS. |
| Scope creep | High | High | The phases above. Stage B and the 4B model are optional. |
