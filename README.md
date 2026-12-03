# Lumen

A private voice and vision assistant that runs entirely on your own laptop. You talk to it, show it things through the laptop webcam or your phone's camera, and it answers out loud. By default, no audio, image or text leaves your network. If you want a stronger model, you can opt in to an API provider (OpenAI-compatible: OpenAI, Gemini, Anthropic, OpenRouter, Groq and others). Camera images and memories still stay local unless you allow them.

Lumen is a working name. Rename it whenever you like.

Status: Phase 0 (measurement) is done. The benchmark harness exists and every model choice has been measured on the reference laptop. Phase 1 (the voice loop) is planned in detail and not started. See [docs/08](docs/08-development-plan.md) for the plan and the reasoning behind each decision.

## What it does

- Holds a spoken conversation, started with a wake word or push-to-talk. It replies out loud, and you can interrupt it mid-sentence.
- Looks at things when asked: describes a scene, reads text, answers questions about what the camera sees.
- Finds objects ("where are my keys?") and says where they are in plain words, or as a clock direction ("at 2 o'clock, close").
- Learns your own objects from about five seconds of video, with no training run.
- Remembers facts and reminders you give it, in a local database.
- Works with the laptop's own mic and camera, or with a phone over Wi-Fi through a browser page. The phone needs no app install.

## Who it's for

People who want help from AI without sending their home, face, documents or voice to a cloud service. Accessibility is a main target, not an add-on. That means blind and low-vision users (scene description, reading, finding things), older users (identifying medicine, reminders) and anyone who needs hands-free control.

## Target hardware

The reference machine is the laptop this project is being built on. Every design decision in these docs was checked against it.

| Part | Spec | What it means for the design |
|---|---|---|
| NVIDIA GPU | RTX 3050 Ti Laptop, 4 GB VRAM | Only one model lives on this GPU: the vision-language "brain". |
| Intel iGPU | UHD Graphics (Tiger Lake) | Runs the object detector through OpenVINO. It also drives the display, which keeps the NVIDIA card free. |
| CPU | i7-11800H, 8 cores / 16 threads | Speech-to-text, text-to-speech, voice detection and the wake word all run here. |
| RAM | 24 GB | Plenty. The app's budget is 6 GB so the laptop stays usable for other work. |
| Disk | SSD | Fast model loading. All models together take about 4 GB. |

Bigger machines can switch to bigger models through a config profile. Machines without an NVIDIA GPU get a CPU-only profile. See [docs/02](docs/02-models-and-hardware.md).

## Documentation

| Doc | Covers |
|---|---|
| [01 Architecture](docs/01-architecture.md) | Components, data flow, process model, phone client, tool API, folder layout |
| [02 Models and hardware](docs/02-models-and-hardware.md) | Every model choice with size, license, device and alternatives. Hardware profiles. |
| [03 Optimization](docs/03-optimization.md) | Resource budgets and the rules that keep the app light. Read this before writing code. |
| [04 Vision and custom objects](docs/04-vision-and-custom-objects.md) | Detection, the VLM, spatial descriptions, teach mode, fine-tuning |
| [05 Privacy and security](docs/05-privacy-and-security.md) | Threat model, data handling, pairing, safety rules for accessibility |
| [06 Roadmap and evaluation](docs/06-roadmap-and-evaluation.md) | Build phases, acceptance numbers, testing, what to measure for a report |
| [07 Agent skills](docs/07-agent-skills.md) | Skills and tools a coding agent can use to build this, and how to vet them |
| [08 Development plan](docs/08-development-plan.md) | Measured results, every decision with its evidence, phase plan, budgets |
| [Phase 1 implementation plan](docs/superpowers/plans/2026-12-03-phase1-voice-loop.md) | Task-by-task, test-first plan for the voice loop |
| [AGENTS.md](AGENTS.md) | Rules every coding agent must follow in this repo |

## Stack

Python 3.12 (managed with uv), FastAPI with WebSockets, Ollama 0.40+ running Qwen3-VL 2B, Moonshine STT (Whisper base for other languages), Silero VAD, openWakeWord, Piper TTS (Kokoro optional), RF-DETR Nano and DINOv2 small on the Intel iGPU through OpenVINO, and SQLite for memory.

## One-time laptop setup

1. Update Ollama to 0.40 or newer and set the environment variables in [docs/03](docs/03-optimization.md#gpu-ollama-settings).
2. In Windows Settings > System > Display > Graphics, set your browser and IDE to "Power saving", so they stay off the NVIDIA GPU.
3. Run these commands:

```bash
uv sync
```
```bash
uv run python scripts/setup_models.py
```
```bash
uv run --group export python scripts/export_vision.py
```
```bash
ollama pull qwen3-vl:2b-instruct-q4_K_M
```
```bash
uv run python -m lumen.bench
```
