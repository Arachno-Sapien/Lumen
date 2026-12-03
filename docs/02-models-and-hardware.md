# 02 Models and hardware

Every model here was picked for one machine first: an RTX 3050 Ti with 4 GB of VRAM, an i7-11800H and 24 GB of RAM. The rule that drives the whole table: the NVIDIA GPU holds exactly one model, the brain. Everything else runs on the CPU or the Intel iGPU.

The numbers below were measured on that laptop on 3 December 2026 with `lumen/bench.py`. The reasoning behind each choice, and what was rejected, is in [docs/08](08-development-plan.md).

## Model choices

| Component | Model | Runtime and device | Disk | Measured speed | Memory | License |
|---|---|---|---|---|---|---|
| Brain (chat + vision) | Qwen3-VL 2B Instruct, Q4_K_M (`qwen3-vl:2b-instruct-q4_K_M`) | Ollama 0.40+, NVIDIA GPU (100%) | 1.9 GB | first sentence 287 ms, 126 tok/s; fresh image first token about 850 ms | +2.6 GB VRAM | Apache 2.0 |
| Speech to text (English) | Moonshine base | ONNX Runtime, CPU, 4 threads | about 250 MB | 175 ms per command, WER 2.8% (synthetic speech) | about 0.2 GB RAM | MIT |
| Speech to text (other languages) | faster-whisper `base`, int8 | CTranslate2, CPU, 4 threads | about 150 MB | 0.6 to 1.05 s, WER 5.6% | about 0.2 GB | MIT |
| Voice activity | Silero VAD v6 (file bundled with faster-whisper) | ONNX Runtime, CPU, 1 thread | 2 MB | 0.2 ms per 32 ms frame | under 50 MB | MIT |
| Wake word | openWakeWord 0.4, custom "hey lumen" model (Phase 7) | ONNX Runtime, CPU, 1 thread | a few MB | 3 ms per 80 ms frame | under 100 MB | Apache 2.0 code. The bundled pre-trained models are CC BY-NC-SA 4.0. |
| Text to speech | Piper, `en_US-lessac-medium` voice | ONNX Runtime, CPU, 3 threads | 60 MB | first sentence 97 ms, RTF 0.053 | about 0.1 GB | Code GPL-3.0. Voice trained on Blizzard 2013 data: non-commercial use only. |
| Text to speech (optional natural voice) | Kokoro-82M int8 | ONNX Runtime, CPU, 3 threads | 88 MB | first sentence 778 ms, RTF 0.44 | about 0.35 GB | Apache 2.0 |
| Object detector | RF-DETR Nano (384 px) | OpenVINO, Intel iGPU | 100 MB | 76 ms (CPU: 200 ms) | about 0.2 GB | Apache 2.0 |
| Object embeddings (teach mode) | DINOv2 ViT-S/14, 384-d | OpenVINO, Intel iGPU | 84 MB | 16 crops in 291 ms (CPU: 1,054 ms) | about 0.15 GB | Apache 2.0 |
| OCR fallback | RapidOCR (PaddleOCR models on ONNX) | ONNX Runtime, CPU | about 15 MB | not measured yet | est. 200 MB | Apache 2.0 |

Measured totals: about 2.9 GB of VRAM at peak, including about 0.3 GB that other apps were using. The hub process is estimated at about 1 GB of RAM. Both are well under the limits in AGENTS.md.

## Why these and not the obvious alternatives

### Brain: Qwen3-VL 2B

A single vision-language model that also handles chat means only one model on the GPU. Measured: 2B fits fully on the GPU and starts speaking in under 300 ms.

Use the `instruct` tag explicitly. The default and "thinking" variants spend tokens reasoning before they answer, which adds latency you can hear.

| Alternative | Why not the default |
|---|---|
| Qwen3-VL 4B (3.3 GB file) | Measured: only 50% fits on the GPU, so it runs at 11.3 tok/s with a 2.0 s first sentence. Use it only on 8 GB+ GPUs. |
| Gemma 3 4B | Same size problem as Qwen3-VL 4B. Its Gemma license is more restrictive than Apache 2.0. |
| Gemma 3n E2B / E4B | Built for on-device use. When last checked, Ollama's build didn't accept image or audio input for it. Re-check before choosing it. |
| Moondream 2 | Tiny and fast at captioning, but weak at conversation. A possible brain for the CPU-only profile. |

Native tool calling on 2B was unreliable (2 of 6 right), so a router handles action choice instead. See docs/01 and docs/08 D2.

### Speech to text: Moonshine base

Whisper's encoder always processes 30 seconds of audio, however short the command. Measured, Whisper `small` took 1.7 to 3.4 s for every command, about the same for a 1.7 s clip and a 6.9 s clip. Moonshine processes only the audio it's given. Base matched Whisper `small`'s accuracy on the test clips (2.8% WER) at 175 ms.

Moonshine is English-only. For Urdu, Hindi, Arabic and other languages, setting `language` in `config.toml` switches to Whisper `base`. That's slower but still usable.

| Alternative | Measured or known result |
|---|---|
| Whisper `small` int8 | 1.7 to 3.4 s, WER 2.8%. Too slow. |
| Whisper `base` int8 | 0.6 to 1.05 s, WER 5.6%. Kept as the multilingual fallback. |
| Moonshine `tiny` | 91 ms but WER 11.8%. Too inaccurate. |
| Moonshine v2 streaming (`moonshine-voice`) | Streams text during speech. Its API is still changing. Re-evaluate later (docs/08 D3). |
| NVIDIA Parakeet TDT 0.6B v3 | Fast and accurate, but 25 European languages only, not Urdu. Not measured. |

### Text to speech: Piper, with Kokoro optional

Kokoro sounds more natural, but its model costs about 500 ms even for a single word (measured; the phonemizer costs nearly nothing), and 778 ms for a short sentence. Piper produces a first sentence in 97 ms. With Piper, a whole voice turn is about 0.9 s. With Kokoro it's about 1.5 s, right at the limit.

So Piper is the default and Kokoro is a "natural voice" setting. When Kokoro is on, the hub plays a pre-made opener ("Sure.", "Let me look.") while it renders the real first sentence.

| Alternative | Trade-off |
|---|---|
| Kokoro fp32 | Measured slower than int8 (1,062 ms). Rejected. |
| Meta MMS-TTS | Covers Urdu and many other languages. CC BY-NC 4.0 and variable quality. Not measured. |

Licensing: Piper's code is GPL-3.0, so if the app is distributed with it, the app must be GPL-compatible. The plan is to license Lumen as GPL-3.0. The lessac voice is non-commercial only. Swap it for a voice whose MODEL_CARD lists CC BY or public-domain training data before any public release.

### Detector: RF-DETR Nano on the Intel iGPU

The Tiger Lake iGPU runs the detector 2.6 times faster than two CPU cores (76 ms against 200 ms) and keeps those cores free for speech. RF-DETR Nano is Apache 2.0. YOLO26n is the other strong option, with the best training tools, but it's AGPL-3.0, and RF-DETR is already fast enough.

Compiling for the iGPU takes 7.7 s cold and 1.3 s with OpenVINO's model cache. Keep `CACHE_DIR` on, and compile in the background at startup (docs/08 D9).

Neither detector knows "keys", "wallet", "glasses" or "medicine". The COCO dataset they're trained on doesn't have those classes. That's why teach mode exists (docs/04).

### Embeddings: DINOv2 small on the Intel iGPU

DINOv2 features are very good at telling one specific object from a similar one, which is exactly what "my mug" versus "a mug" needs. On the iGPU, 16 crops take 291 ms, so a taught-object search (detector plus embeddings) is about 370 ms. Searches are capped at 16 crops to stay inside the 400 ms target. DINOv3 ships under Meta's custom DINOv3 license. DINOv2 is plain Apache 2.0.

## Hardware profiles

The profile in `config.toml` picks a row. Profiles live in code as one dict, not as separate files.

| Profile | For | Brain | STT | TTS | Detector + embeddings | Ollama `keep_alive` |
|---|---|---|---|---|---|---|
| `cpu` | No NVIDIA GPU, 16 GB+ RAM | `qwen3-vl:2b-instruct` on CPU (expect 3 to 8 s replies), or Moondream 2 | Moonshine base | Piper | OpenVINO CPU or iGPU | 10m |
| `laptop-4gb` (default) | RTX 3050 / 3050 Ti / 2050 class, 4 GB | `qwen3-vl:2b-instruct-q4_K_M`, GPU | Moonshine base, CPU | Piper, CPU | OpenVINO iGPU | -1 |
| `gpu-8gb` | RTX 3060 / 4060 class, 8 GB | `qwen3-vl:4b-instruct` Q4, GPU | Moonshine base, CPU | Piper or Kokoro | OpenVINO iGPU, or CPU | -1 |
| `gpu-12gb` | 12 GB+ or Apple M-series with 16 GB+ | Qwen3-VL 8B Q4 | Moonshine base, or Whisper on GPU for other languages | Kokoro | ONNX Runtime CUDA | -1 |

### Battery modifier

When `psutil.sensors_battery()` reports the laptop is unplugged, these changes apply on top of the profile. The wake word rule is a hypothesis: idle listening measured only 0.33% CPU with the wake word on (0.04% without). Phase 7 measures real battery drain before this rule is kept (docs/08 D15).

| Setting | On AC | On battery |
|---|---|---|
| Wake word | on | off, push-to-talk only (pending the Phase 7 measurement) |
| Ollama `keep_alive` | -1 (always loaded) | 10m |
| Guide mode frame rate | 2 fps | 1 fps |
| Vision model idle unload | 5 min | 1 min |

## Measured numbers

From `data/logs/bench.jsonl`, 3 December 2026, on AC power, with normal background apps running. The STT accuracy figures come from synthetic speech. Phase 1 adds real-microphone numbers.

| Stage | Target | Measured p50 | Measured p95 | Notes |
|---|---|---|---|---|
| VAD end-of-speech decision | 300 ms (silence timeout) | setting | | |
| STT, Moonshine base, short command | under 350 ms | 175 ms | 186 ms | WER 2.8% (synthetic) |
| Router, rules | about 0 ms | | | JSON fallback: 182 ms p50 |
| LLM first token, text, cached prefix | under 300 ms | 21 ms | 22 ms | first ever load: 33.7 s, normal reload 3.3 s |
| LLM first sentence complete | under 600 ms | 287 ms | 290 ms | 126 tokens/s |
| TTS first sentence audio, Piper | under 250 ms | 97 ms | 107 ms | Kokoro: 778 ms |
| End-to-end voice (stop talking to first audio) | under 1.5 s | about 860 ms (sum of stages) | | measure for real in Phase 1 |
| VLM fresh image, first token | | about 850 ms | 912 ms | image prefill about 780 ms |
| `look()` end to end | under 4 s | about 1.9 s (sum of stages) | | measure in Phase 2 |
| Detector, RF-DETR Nano, iGPU | | 76 ms | 78 ms | |
| Embeddings, 16 crops, iGPU | | 291 ms | 405 ms | |
| `find_object()` taught object | under 400 ms | about 370 ms (sum) | | measure in Phase 5 |
| Idle CPU (listening, VAD + wake word) | under 5% | 0.33% | | 15 s real-time run |
| VRAM (Ollama, 2B loaded, with image) | under 3.6 GB | 2.94 GB | | includes about 0.3 GB used by other apps |
| App RAM | under 6 GB | about 1 GB (estimate) | | measure in Phase 1 |
