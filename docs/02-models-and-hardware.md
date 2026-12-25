# 02 Models and hardware

Every model here was picked for one machine first: an RTX 3050 Ti with 4 GB of VRAM, an i7-11800H and 24 GB of RAM. The rule that drives the whole table: the NVIDIA GPU holds exactly one model, the brain. Everything else runs on the CPU or the Intel iGPU.

The numbers below were measured on that laptop on 3 December 2026 with `lumen/bench.py`, and repeat runs on 6 and 24 December showed no regressions. The detector and embedding models are now part of the app. The reasoning behind each choice, and what was rejected, is in [docs/08](08-development-plan.md).

## Model choices

| Component | Model | Runtime and device | Disk | Measured speed | Memory | License |
|---|---|---|---|---|---|---|
| Brain (chat + vision) | Qwen3-VL 2B Instruct, Q4_K_M (`qwen3-vl:2b-instruct-q4_K_M`) | Ollama 0.40+, NVIDIA GPU (100%) | 1.9 GB | first sentence 287 ms, 126 tok/s; fresh image first token about 850 ms | +2.6 GB VRAM | Apache 2.0 |
| Speech to text (English) | Moonshine base | ONNX Runtime, CPU, 4 threads | about 250 MB | 175 ms per command, WER 2.8% (synthetic speech) | about 0.2 GB RAM | MIT |
| Speech to text (other languages) | faster-whisper `base`, int8 | CTranslate2, CPU, 4 threads | about 150 MB | 0.6 to 1.05 s, WER 5.6% | about 0.2 GB | MIT |
| Voice activity | Silero VAD v6 (file bundled with faster-whisper) | ONNX Runtime, CPU, 1 thread | 2 MB | 0.2 ms per 32 ms frame | under 50 MB | MIT |
| Wake word | openWakeWord 0.4, bundled "hey jarvis" model. "Hey Lumen" uses the speech recogniser instead (docs/08 D21) | ONNX Runtime, CPU, 1 thread | a few MB | 2.5 to 3 ms per 80 ms frame | under 100 MB | Apache 2.0 code. The bundled pre-trained models are CC BY-NC-SA 4.0. |
| Text to speech | Piper, `en_US-lessac-medium` voice | ONNX Runtime, CPU, 3 threads | 60 MB | first sentence 97 ms, RTF 0.053 | about 0.1 GB | Code GPL-3.0. Voice trained on Blizzard 2013 data: non-commercial use only. |
| Text to speech (optional British voices) | Piper `en_GB-vctk-medium` (109 speakers) and `en_GB-northern_english_male-medium` | same as above | 77 and 63 MB | first sentence 97 to 140 ms, against 123 ms for lessac in the same run | about 0.1 GB | CC BY 4.0 and CC BY-SA 4.0 |
| Text to speech (optional natural voice) | Kokoro-82M int8 | ONNX Runtime, CPU, 3 threads | 88 MB | first sentence 778 ms, RTF 0.44 | about 0.35 GB | Apache 2.0 |
| Object detector | RF-DETR Nano (384 px) | OpenVINO, Intel iGPU | 100 MB | 76 ms (CPU: 200 ms) | about 0.2 GB | Apache 2.0 |
| Object embeddings (teach mode) | DINOv2 ViT-S/14, 384-d | OpenVINO, Intel iGPU | 84 MB | 16 crops in 291 ms (CPU: 1,054 ms) | about 0.15 GB | Apache 2.0 |
| OCR fallback | RapidOCR (PaddleOCR models on ONNX) | ONNX Runtime, CPU | about 15 MB | not measured yet | est. 200 MB | Apache 2.0 |

Measured totals: about 2.9 GB of VRAM at peak, including about 0.3 GB that other apps were using. The running app uses 0.9 GB of RAM idle and peaked at 1.2 GB over 33 turns, without the vision models. Both are well under the limits in AGENTS.md.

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

Whisper's encoder always processes 30 seconds of audio, however short the command. Measured, Whisper `small` took 1.7 to 3.4 s for every command, about the same for a 1.7 s clip and a 6.9 s clip. Moonshine processes only the audio it's given. Base matched Whisper `small`'s accuracy on the synthetic test clips (2.8% WER) at 175 ms. On 50 real recordings from one speaker it scored about the same as Whisper `base` (9.5% against about 9%) and was 8 times faster. The recordings were quiet, with peaks around 4% of full scale, but boosting them before transcription made no clear difference, so the app doesn't.

One weakness showed up in Phase 1. When a clip starts with a long quiet stretch, Moonshine base returns an empty transcript: over two runs, 21 to 27 of 50 commands with 1.3 s of near-silence first, and 44 to 48 of 50 with light background noise. With 0.3 s or less it was 0 of 50, and at 0.5 s at most 1 of 50. The Moonshine paper says the models are trained on variable-length speech without zero-padding ([docs/10](10-references.md), ref 2), which would explain it, though we haven't tested that explanation. The app keeps 480 ms before speech for this reason.

This Moonshine model is English-only. For Urdu, Hindi, Arabic and other languages, setting `language` in `config.toml` switches to Whisper `base`. That's slower but still usable.

| Alternative | Measured or known result |
|---|---|
| Whisper `small` int8 | 1.7 to 3.4 s, WER 2.8%. Too slow. |
| Whisper `base` int8 | 0.6 to 1.05 s, WER 5.6%. Kept as the multilingual fallback. |
| Moonshine `tiny` | 91 ms but WER 11.8%. Too inaccurate. |
| Moonshine v2 streaming (`moonshine-voice`) | Streams text during speech. Its API is still changing. Re-evaluate later (docs/08 D3). MIT in every language, unlike the older non-English Moonshine models, some of which are non-commercial. |
| NVIDIA Parakeet TDT 0.6B v3 | Fast and accurate, but 25 European languages only, not Urdu. Not measured. |

### Text to speech: Piper, with Kokoro optional

Kokoro sounds more natural, but its model costs about 500 ms even for a single word (measured; the phonemizer costs nearly nothing), and 778 ms for a short sentence. Piper produces a first sentence in 97 ms. With Piper, a whole voice turn is about 0.9 s. With Kokoro it's about 1.5 s, right at the limit.

Users pick a voice at the end of setup, later on the dashboard's Settings page, or with `uv run python -m lumen.voices`. All three let them hear it first. Settings also changes loudness and speed. Behind it, the `voice` setting in `config.toml` names a Piper voice. For a voice with several speakers, add the speaker after a colon, for example `en_GB-vctk-medium:p254`. Kokoro's British voices took 1.1 to 1.3 s for a short sentence on 24 December, too slow for live replies.

So Piper is the default and Kokoro is a planned "natural voice" setting. It isn't built. The idea is that the hub plays a pre-made opener ("Sure.", "Let me look.") while it renders the real first sentence.

| Alternative | Trade-off |
|---|---|
| Kokoro fp32 | Measured slower than int8 (1,062 ms). Rejected. |
| Meta MMS-TTS | Covers Urdu and many other languages. CC BY-NC 4.0 and variable quality. Not measured. |

Licensing: Piper's code is GPL-3.0-or-later, so if the app is distributed with it, the app must be GPL-compatible. Lumen is licensed under GPL-3.0-or-later. The lessac voice is for research and other non-commercial use only. The shipped `config.toml` therefore names `en_GB-northern_english_male-medium` (CC BY-SA 4.0). lessac is only the fallback when no voice is set.

### Detector: RF-DETR Nano on the Intel iGPU

The Tiger Lake iGPU runs the detector 2.6 times faster than two CPU cores (76 ms against 200 ms) and keeps those cores free for speech. RF-DETR Nano is Apache 2.0. YOLO26n is the other strong option, with the best training tools, but it's AGPL-3.0, and RF-DETR is already fast enough.

Compiling for the iGPU takes 7.7 s cold and 1.3 s with OpenVINO's model cache. Keep `CACHE_DIR` on, and compile in the background at startup (docs/08 D9).

Neither detector knows "keys", "wallet", "glasses" or "medicine". The COCO dataset they're trained on doesn't have those classes. That's why teach mode exists (docs/04).

### Embeddings: DINOv2 small on the Intel iGPU

DINOv2 features are very good at telling one specific object from a similar one, which is exactly what "my mug" versus "a mug" needs. On the iGPU, 16 crops take 291 ms. The plan was to stop at 16, for a search of about 370 ms, but that found too few objects. Searches now use up to 32 crops and take about 1 s, over the 400 ms target. DINOv3 ships under Meta's custom DINOv3 license. DINOv2 is plain Apache 2.0.

## Hardware profiles

The profile in `config.toml` picks a row. Profiles live in code as one dict, not as separate files. Only `laptop-4gb` and `cpu` exist in the code today, and only `laptop-4gb` has been tested. The two larger rows are recommendations for whoever has that hardware.

| Profile | For | Brain | STT | TTS | Detector + embeddings | Ollama `keep_alive` |
|---|---|---|---|---|---|---|
| `cpu` | No NVIDIA GPU, 16 GB+ RAM | `qwen3-vl:2b-instruct` on CPU (expect 3 to 8 s replies), or Moondream 2 | Moonshine base | Piper | OpenVINO CPU or iGPU | 10m |
| `laptop-4gb` (default) | RTX 3050 / 3050 Ti / 2050 class, 4 GB | `qwen3-vl:2b-instruct-q4_K_M`, GPU | Moonshine base, CPU | Piper, CPU | OpenVINO iGPU | -1 |
| `gpu-8gb` | RTX 3060 / 4060 class, 8 GB | `qwen3-vl:4b-instruct` Q4, GPU | Moonshine base, CPU | Piper or Kokoro | OpenVINO iGPU, or CPU | -1 |
| `gpu-12gb` | 12 GB+ or Apple M-series with 16 GB+ | Qwen3-VL 8B Q4 | Moonshine base, or Whisper on GPU for other languages | Kokoro | ONNX Runtime CUDA | -1 |

### Battery modifier

Built in Phase 7, except for the wake word rule. `psutil.sensors_battery()` is read whenever one of these is used, so unplugging takes effect at once. The wake word stays on: idle listening measured only 0.33% CPU with it and 0.04% without, and the drain test that decides this rule (docs/08 D15) needs a laptop with a healthy battery, which the reference laptop no longer has: `uv run python scripts/experiments.py battery NAME`.

| Setting | On AC | On battery |
|---|---|---|
| Wake words | on | on. Turning them off is undecided, because the drain test couldn't be run. |
| Ollama `keep_alive` | -1 (always loaded) | 10m |
| Guide mode frame rate | 2 fps | 1 fps |
| Vision model idle unload | 5 min | 1 min |

## Measured numbers

Component rows are from `data/logs/bench.jsonl`, 3 December 2026, on AC power, with normal background apps running. The end-to-end, barge-in, idle CPU and RAM rows are from the running app on 24 December (raw logs in [results/](results/), reproduce with `scripts/experiments.py`). Speech is synthetic except in the two real-voice rows.

| Stage | Target | Measured p50 | Measured p95 | Notes |
|---|---|---|---|---|
| VAD end-of-speech decision | 300 ms (silence timeout) | setting | | |
| STT, Moonshine base, short command | under 350 ms | 175 ms | 186 ms | WER 2.8% (synthetic) |
| STT, Moonshine base, real voice | WER about 10% | 109 to 129 ms | 186 to 438 ms | WER 9.5% (11.0% before folding spellings such as "twenty" and "20"), 95% interval 4 to 16%. 50 commands, one speaker, laptop mic. Whisper base: 9.0%, 1,008 to 1,077 ms. |
| Right action from real voice | | 47 of 50 | | 94%, 95% interval 84 to 98% |
| Router, rules | about 0 ms | under 1 ms | | JSON fallback: 182 ms p50 measured alone, about 450 ms median inside the running app |
| LLM first token, text, cached prefix | under 300 ms | 21 ms | 22 ms | first ever load: 33.7 s, normal reload 3.3 s |
| LLM first sentence complete | under 600 ms | 287 ms | 290 ms | 126 tokens/s |
| TTS first sentence audio, Piper | under 250 ms | 97 ms | 107 ms | Kokoro: 778 ms |
| End-to-end voice (stop talking to first audio) | under 1.5 s | 600 and 605 ms | 1,616 and 1,593 ms | 24 December 2026, two runs of 27 synthetic commands through the real loop, including the 300 ms silence. Chat replies alone: about 1.0 to 1.7 s. |
| End-to-end voice, live | under 1.5 s, p95 under 2.5 s | 1,262 ms | 1,975 ms | 37 spoken turns by one person, 24 and 25 December 2026, laptop and phone, speaker delay included. Camera and search turns are counted separately. |
| Barge-in, start of speech to silence | under 300 ms | 414 and 454 ms | | talking over Lumen, headphone mode only. Synthetic, three runs of 3 (410 to 483 ms). Over target. On speakers the default is Enter or the wake word (docs/09, Finding 5) |
| VLM fresh image, first token | | about 850 ms | 912 ms | image prefill about 780 ms |
| `look` and `read_text` end to end | under 4 s | 1.9 to 2.3 s | 2.7 s (longest of 26) | three rehearsals, synthetic voice, stock photo, without the time to open a camera. Live, with a real camera: median 3.4 s over 12 questions, from 1.2 to 3.9 s, and 6.2 s once before the 25 December changes. |
| Detector, RF-DETR Nano, iGPU | | 76 ms | 78 ms | |
| Embeddings, 16 crops, iGPU | | 291 ms | 405 ms | |
| Search for a taught object | under 400 ms | about 970 ms | | over target: up to 32 crops instead of 16, because 16 found too little |
| Idle CPU (listening, VAD + wake word) | under 5% | 0.32% | | real app, 60 s, quiet room. With people talking nonstop nearby, "hey Lumen" adds about 1.8%. |
| VRAM (Ollama, 2B loaded, with image) | under 3.6 GB | 2.94 GB | | includes about 0.3 GB used by other apps |
| App RAM | under 6 GB | 2.9 GB, or about 3.5 GB with the dashboard window | | app 1.5 GB plus Ollama 1.4 GB during a rehearsal with the vision models loaded, plus 0.64 GB for the window, measured separately |
