# 03 Optimization

Lumen shares a laptop with the person using it. If it makes the fans scream, drains the battery in an hour or makes the browser stutter, nobody will leave it running, and an assistant that isn't running doesn't help anyone. This doc is the rulebook for staying light. Read it before writing code.

The voice and vision rules here are in force today, and so is battery mode, except for its wake word rule. INT8 quantization, detector reuse and RapidOCR haven't been built.

## Five principles

1. The NVIDIA GPU has one tenant. Only the brain model lives in its 4 GB. Everything else runs on the CPU or the Intel iGPU. Two models fighting over VRAM is the fastest way to turn a 1 s reply into a 6 s one.
2. Nothing runs unless it has to. The pipeline is a chain of gates, and each gate is cheaper than the one after it. Most of the time only the cheapest gate is running.
3. Use the cheapest thing that answers. Use a regex before the LLM, the detector before the VLM, and SQLite FTS before a vector index.
4. Stream everything. Start speaking after the first sentence and start transcribing the moment speech ends. Never wait for a whole result when part of it is useful.
5. Measure, don't guess. Every stage logs its timing from day one. An optimization without a before and after number is a guess.

## Budgets for the reference laptop

| Resource | Budget | Why this number |
|---|---|---|
| NVIDIA VRAM | 3.6 GB of 4 GB | Leaves about 400 MB for the driver and CUDA context |
| App RAM (hub + Ollama) | 6 GB of 24 GB | The laptop has to stay usable for a browser, an IDE and Office |
| CPU, idle listening | under 5% total | This is the always-on cost. It decides battery life. |
| CPU, during a turn | short bursts are fine | STT and TTS are short and spiky. Keep sustained load low. |
| Voice latency, p50 | 1.5 s from end of speech to first audio | Feels conversational. Over about 2 s feels broken. |
| Vision latency, p50 | 4 s from question to first audio | One image prefill on a 2B VLM, plus speech |
| Time from launch to ready | under 20 s | Model loads from SSD plus warm-up |
| Disk for all models | under 5 GB | |

## The gating chain

This is where most of the savings come from. Each row runs only if the row above it fired.

| Gate | What runs | Cost while running | How often it runs |
|---|---|---|---|
| 0. Mic capture | 16 kHz mono Int16 into a ring buffer | almost nothing | always (while listening) |
| 1. Silero VAD | 512-sample (32 ms) frames, 1 thread | well under 1% CPU | always |
| 2. Wake words | openWakeWord on 80 ms frames for "hey Jarvis". For "hey Lumen", Moonshine on each finished utterance. | about 3 to 4% of one core, plus about 0.3 CPU seconds per second of nearby speech (measured) | always |
| 3. STT | Moonshine base on the finished utterance | 175 ms burst on 4 cores (measured) | once per command |
| 4. Fast path | regex table | microseconds | once per command |
| 5. LLM | Ollama, GPU | about 0.5 to 2 s of GPU | commands that need thinking |
| 6. Vision | detector, then VLM only if needed | 50 ms to 3 s | only when a tool asks |
| 7. TTS | Piper, sentence by sentence | about 0.05 s of CPU per 1 s of speech (measured RTF 0.053) | while replying |

On battery, gate 2 could be replaced by push-to-talk, so the idle cost would be gates 0 and 1 only. The drain test in docs/08 D15 decides whether that's worth it.

## GPU: Ollama settings

Ollama 0.40 or newer is required; 0.19 refused to pull Qwen3-VL. `scripts/setup_models.py` offers to set these for your Windows user. To do it by hand, use System Properties, Environment Variables. Either way, restart Ollama from the tray icon afterwards. They apply to everything you use Ollama for. Also set browsers and IDEs to "Power saving" in Windows Settings > System > Display > Graphics, because they were measured holding 233 to 435 MB of NVIDIA VRAM (docs/08 D11).

| Variable | Value | Effect |
|---|---|---|
| `OLLAMA_FLASH_ATTENTION` | `1` | Less memory for attention. Required for KV cache quantization. Newer Ollama enables it automatically where supported, but setting it removes the guesswork. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Halves KV cache memory compared to f16, with very small quality loss. It's a global setting. If a model refuses to load, try `f16` first. |
| `OLLAMA_CONTEXT_LENGTH` | `4096` | The 256K context Qwen3-VL supports would eat the whole GPU. 4K covers the system prompt, 6 turns and one image. |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Stops a second model from silently loading and pushing the brain out of VRAM. |
| `OLLAMA_NUM_PARALLEL` | `1` | One request at a time. Each parallel slot reserves its own KV cache. |
| `OLLAMA_KEEP_ALIVE` | `-1` | Keep the model loaded. Lumen also sends this with every request (`10m` on battery). Leaving it out of one request makes Ollama unload the model five minutes later, and the next answer then waits several seconds. |

### Context discipline

- The system prompt is byte-for-byte identical on every request. Ollama (llama.cpp underneath) reuses the KV cache for a matching prefix, so the prompt isn't re-processed every turn. Never put the current time or other changing values in the system prompt. Put them in the latest user message.
- Keep 6 turns of history and drop older ones. Fewer tokens means faster prefill.
- Never keep images in history. Store the text the model said about the image instead.
- Cap spoken replies with `num_predict` at about 200 tokens. `temperature` is 0.3 for chat and 0 for the router.
- Use the `instruct` model tag so no tokens are spent on hidden reasoning.

### Image cost is fixed, so send small frames

The first version of this doc said bigger images cost more VLM tokens. Measurement proved that wrong for Qwen3-VL in Ollama. A 512 px frame and a 1,024 px frame both became about 1,060 to 1,250 image tokens and both took about 780 ms to prefill. Ollama resizes images itself. So the image cost is a fixed ~0.8 s per fresh image, and the only thing extra pixels buy is upload time.

| Task | What to send | Reason |
|---|---|---|
| Any VLM question (scene, label, sign) | 640 px long side, JPEG quality 80 (about 50 KB) | Same VLM cost as larger frames, a third of the bytes |
| Small text the VLM misreads | A crop around the text (from the detector box), at 640 px | Cropping gives the text more of the model's fixed pixel budget |
| Reading a full page (planned) | RapidOCR on the CPU at full resolution | Doesn't depend on the VLM's internal resize at all |
| Guide mode | No VLM. Detector + embeddings only, at 384 px. | Runs repeatedly, has to be cheap |

Never send the same image twice in a row without a reason. Ollama reuses the cached prompt for an identical image (measured: a repeat took about 120 ms instead of about 850 ms), so reuse the last answer instead of asking again.

## CPU: thread budget

The i7-11800H has 8 physical cores and 16 threads. Hyper-threads add little for matrix maths, so plan in physical cores. Libraries default to using every thread they can see. Three libraries doing that at once means 48 threads fighting over 8 cores, and everything gets slower.

| Consumer | Threads | Set with |
|---|---|---|
| Moonshine (ONNX Runtime) | 4 | The package builds its sessions with default options, so rebuild `encoder` and `decoder` with `SessionOptions.intra_op_num_threads = 4` |
| Whisper `base` fallback (faster-whisper) | 4 | `WhisperModel(..., cpu_threads=4, num_workers=1)`. Only loaded for non-English. |
| Piper (ONNX Runtime) | 3 | Rebuild `voice.session` with `intra_op_num_threads = 3`, `inter_op_num_threads = 1` |
| Silero VAD | 1 | its own ORT session with `intra_op_num_threads = 1` |
| openWakeWord | 1 | `inference_framework="onnx"`, single thread |
| DINOv2 / detector (OpenVINO, CPU fallback) | 2 | `ov.Core().compile_model(..., config={"INFERENCE_NUM_THREADS": 2})` |
| OS, Ollama process, browser | rest | |

STT and TTS almost never run at the same moment (STT finishes before the reply starts), so they can share cores. Also set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in the environment at startup, before importing anything numeric, so stray NumPy/OpenMP code doesn't spin up its own thread pool.

## Audio pipeline details

| Setting | Value | Why |
|---|---|---|
| Sample format | 16 kHz, mono, Int16 | What Silero, openWakeWord and Whisper all want. No resampling inside the hub. |
| VAD frame | 512 samples (32 ms) | Silero's native frame size at 16 kHz |
| Pre-roll buffer | 480 ms ring buffer (15 frames) | Keeps the start of the command. Don't make it longer: with a 1.5 s buffer, Moonshine returned an empty transcript for 21 to 48 of 50 commands, depending on room noise. With 0.3 s of quiet or less it was 0 of 50. Speech onset uses up part of the 480 ms, so the quiet part stays near that. |
| End-of-speech silence | 300 ms default, configurable | Shorter cuts people off. Longer adds latency directly. Older users and people with speech differences may need 600 to 800 ms. Make it a setting. |
| Max utterance | 15 s | Bounds STT time and memory |

Why Moonshine and not Whisper for English: Whisper's encoder always processes a 30-second window, so a 2-second command costs as much as a 30-second one. Measured, Whisper `small` took 1.7 to 3.4 s for every command. Moonshine works on the actual audio length (175 ms). Whisper `base` is still the fallback for languages Moonshine doesn't cover. When it runs, use these settings:

```python
segments, info = model.transcribe(
    audio,                       # float32 numpy array, already 16 kHz
    language="en",               # fixed: skips the language-detection pass
    beam_size=1,                 # greedy: big speedup, small accuracy cost
    vad_filter=False,            # Silero already trimmed silence
    condition_on_previous_text=False,
    without_timestamps=True,
)
```

TTS streaming: split the LLM's token stream into sentences on `.`, `!` and `?` followed by a space. The first sentence can be as short as 5 characters, so speech starts early. Later ones need at least 20 characters, so "Dr." doesn't become its own sentence. Synthesize sentence 1 while the LLM produces sentence 2. Prompt the model to open with a short first sentence ("Sure." or a direct answer), which gets audio out faster.

Playback: one speaker stream opens at startup and stays open. Opening a new one for each sentence blocked the event loop for about 100 ms each time and cut sentence endings on the reference laptop.

Barge-in: by default, only the lamp, Talk, Enter or "hey Jarvis" stops a reply, because on speakers Lumen can't tell its own voice from the user's. The rest of this paragraph is about talk-over interruption, which is for headphones (`voice_interrupt = true`). While speaking, if VAD sees 7 speech frames in a row (224 ms), stop playback, clear the TTS queue and cancel the turn task. Cancelling closes the Ollama stream, which frees the GPU right away. This misses the 300 ms target: speech has to ramp up before the VAD is confident, so typical detection takes about 290 to 320 ms, and stopping took 410 to 483 ms in the rehearsals. Four frames would bring typical detection to 192 ms, but could let Lumen interrupt itself through the laptop speakers. That needs a real-microphone test before it changes.

## Vision pipeline details

- Frames are fetched on demand only (docs/01). There is no continuous video upload.
- The laptop webcam opens lazily and closes after 60 s with no requests.
- Guide mode runs at 1 to 2 fps with motion gating. Shrink each frame to 160x120 grayscale, compare it with the last processed one (mean absolute difference) and skip it if almost nothing changed. This costs well under 1 ms and skips most frames when the phone is held still.
- Not built: reuse detector output for about 1 s. Back-to-back questions about the same scene don't need a new pass.
- Embed crops, not whole frames, at 224 px for DINOv2.
- Not built: quantize the detector and DINOv2 to INT8 with OpenVINO's NNCF post-training quantization. Use about 300 of your own frames as calibration data. Check accuracy on the test set before and after.
- Always set OpenVINO's `CACHE_DIR` (`data/models/ov-cache`). Measured: compiling RF-DETR for the iGPU takes 7.7 s cold and 1.3 s from the cache.
- Compile the vision models in the background, one at a time, once the voice models are ready, so the first "find my keys" doesn't pay for it.
- Unload the detector and DINOv2 after 5 minutes without use (1 minute on battery). Reloading from the cache takes 1 to 2 s.

## Memory (RAM)

- Load lazily: vision models load on first use, not at startup. Voice models load at startup because every turn needs them.
- Never keep more than one copy of a frame. Decode the JPEG once into a NumPy array and pass views, not copies, to crops.
- Every queue is bounded (docs/01). A bounded queue that drops old items can't grow without limit.
- SQLite uses WAL mode. No ORM.
- Don't add LangChain, LlamaIndex or similar frameworks. They pull in hundreds of MB of dependencies to wrap one HTTP call. Choosing the action is one file of plain Python (`router.py`).

## Network

- Mic audio is about 32 KB/s up, TTS about 44 KB/s down while speaking (Piper), and frames about 50 KB each on request. Any home Wi-Fi handles this.
- Send raw PCM rather than Opus. Opus would save bandwidth Lumen doesn't need and cost CPU on both ends.
- Use one WebSocket per client. Don't open a new connection per request.

## Power and heat

- Battery mode (docs/02) shortens keep-alive, unloads the vision models after 1 minute and slows guide mode to 1 fps.
- Laptop GPUs throttle under sustained load. Short spoken answers keep GPU bursts short, which helps more than any setting.
- Check Windows' power mode. "Best power efficiency" can cap CPU boost, which slows STT and TTS. Run the bench in each power mode and record the difference. The app can read the battery state but shouldn't change power settings by itself.

## Startup and warm-up

The first inference on every runtime is slow, because of kernel compilation, cache allocation and lazy page-ins. At startup, run each voice model once on dummy input in the background: half a second of silence through STT, one word through TTS, and an empty Ollama call that loads the model with `keep_alive=-1`. Say "Ready" when done. Target: ready in under 20 s from launch, and the first real request is as fast as the hundredth.

## Measuring

The app writes one JSON line per turn to `data/logs/turns.jsonl`:

```json
{"at": "2026-12-24T20:42:53", "stt_ms": 120.0, "route": "chat", "route_ms": 352.8, "first_sentence_ms": 907.9, "first_audio_ms": 1005.1, "barge_in": false}
```

`stt_ms` and `route_ms` are durations. `first_sentence_ms` and `first_audio_ms` count from the moment the user stopped talking, so they include the 300 ms end-of-speech wait. `first_audio_ms` also includes the speaker delay the driver reports (0.18 s on the reference laptop). Logs from before the evening of 24 December leave that delay out. (Logs made before 24 December 2026 left that wait out and read about 320 ms too low.) A turn with no spoken reply logs `null`. A crash inside a turn adds an `error` field with the exception type. A camera question adds `frame_ms`, the time to open the camera and get one picture. A typed question has `"typed": true` instead of `stt_ms`.

`python -m lumen.bench turns` summarises the log, and the dashboard's Health page shows the medians of the last 20 questions. RAM, VRAM and CPU are sampled by `lumen/bench.py`, not per turn.

Transcripts are not logged unless debug mode is on (see docs/05).

| Tool | Use it for |
|---|---|
| `psutil` | RAM (RSS) and CPU % of the hub process, sampled every second |
| `pynvml` (the `nvidia-ml-py` package) | VRAM used, GPU utilization |
| `nvidia-smi dmon` | A quick live view while testing |
| `py-spy top --pid <pid>` | Sampling profiler. It shows where Python time goes without code changes. |
| OpenVINO `benchmark_app -m model.xml -d GPU` vs `-d CPU` | Picking the device for the detector and DINOv2 |
| Task Manager, Performance tab | Checking Intel iGPU vs NVIDIA engine usage |

The GPU slows its clock after a few idle seconds. After a 3 s gap the router's model call took 363 ms instead of 163 ms (docs/09, Finding 2). So benchmark with realistic gaps, and treat back-to-back numbers as a best case. A planned fix is to wake the GPU with a tiny request when speech starts.

Report p50 and p95, not averages. One slow outlier in five is what users notice.

## Anti-patterns

| Don't | Do instead |
|---|---|
| Stream video to the VLM continuously | Fetch one frame when a tool asks |
| Use Whisper for short English commands | Moonshine. Whisper pads every clip to 30 s. |
| Load an STT or TTS model on CUDA next to the LLM | CPU. Leave the spare VRAM as headroom (docs/08 D13). |
| Send big frames "for quality" | 640 px. Ollama resizes anyway. |
| Leave thread counts at library defaults | Explicit budget (above) |
| Load every model at startup "to be ready" | Lazy vision models with idle unload |
| Use an unbounded `asyncio.Queue()` | `asyncio.Queue(maxsize=N)` plus a drop-oldest policy |
| Put the date or time in the system prompt | Put it in the user message, so the prefix cache stays valid |
| Spawn a process per request | One process, a thread pool for native calls |
| Use Python loops over pixels | NumPy or OpenCV vectorized calls |
| Use `print` debugging inside the audio callback | Push to a queue, log outside the callback |
| Add a vector DB for 2,000 vectors | A NumPy matrix multiply. It takes microseconds at this size. |

## Checklist before merging a change

- [ ] Benchmark run, p50/p95 compared with the last recorded numbers in docs/02
- [ ] VRAM peak under 3.6 GB, RAM under 6 GB
- [ ] Idle CPU still under 5% (leave it listening for 2 minutes, read the average)
- [ ] No new model loaded at import time
- [ ] No new unbounded queue or list that grows per frame or per turn
- [ ] Thread counts set for any new native library
