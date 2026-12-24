# Lumen

A private voice and vision assistant that runs entirely on your own laptop. You talk to it, show it things through the laptop webcam or your phone's camera, and it answers out loud. By default, no audio, image or text leaves your network. If you want a stronger model, you can opt in to an API provider (OpenAI-compatible: OpenAI, Gemini, Anthropic, OpenRouter, Groq and others). Camera images and memories still stay local unless you allow them.

Lumen is a working name. Rename it whenever you like.

Status on 24 December 2026: Phases 0 to 6 are built. The voice part has been used in real conversations. Seeing, finding, teaching, memory and the phone page pass their automated tests, but haven't been tried yet with a real camera, a real phone or daily use. Teaching personal objects is a prototype that misses its accuracy target. [docs/09](docs/09-research-foundation.md#4-status-of-every-part) lists the status of every part, and [docs/08](docs/08-development-plan.md) has the plan and the reasoning.

## What it does

| Say | What happens |
|---|---|
| "Hey Jarvis", or press Enter | Lumen listens. It replies out loud, and Enter or the wake word interrupts it. |
| "What's in front of me?", "Is the door open?" | Takes one picture and describes it |
| "Read this for me" | Reads printed text aloud |
| "Where is the remote?", "Guide me to the chair" | Finds it and says where, or keeps looking and updates the direction |
| "This is my insulin pen" | Learns to recognise your own things from 5 seconds of video (prototype) |
| "Remember that my locker code is 4512" | Reads it back and saves it if you say yes |
| "What's my locker code?", "What do you remember?" | Repeats your notes in your own words |
| "Remind me to call Ali at five" | Speaks up at that time, while Lumen is running |
| "Forget that", "Forget everything" | Deletes notes, after checking with you |
| "What time is it?", "Pause listening", "Stop looking" | Instant commands, no AI involved |

It never says something is safe. Asked "Can I cross?", it says it can't tell, then describes what it sees.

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
| [09 Research foundation](docs/09-research-foundation.md) | For the paper: motivation, research questions, theory behind every phase, results so far, evaluation protocol, limitations |
| [10 References](docs/10-references.md) | Every cited paper, standard and project with links. BibTeX in [references.bib](docs/references.bib) |
| [Results](docs/results/) | Raw per-turn logs of the synthetic-voice rehearsals |
| [Phase 1 implementation plan](docs/superpowers/plans/2026-12-03-phase1-voice-loop.md) and [fixes](docs/superpowers/plans/2026-12-03-phase1-fixes.md) | Task-by-task, test-first plans for the voice loop |
| [AGENTS.md](AGENTS.md) | Rules every coding agent must follow in this repo |

## Stack

Python 3.12 (managed with uv), Ollama 0.40+ running Qwen3-VL 2B, Moonshine STT (Whisper base for other languages), Silero VAD, openWakeWord, Piper TTS, RF-DETR Nano and DINOv2 small on the Intel iGPU through OpenVINO, SQLite encrypted with SQLCipher, and Starlette with WebSockets for the phone page.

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

## Running it

Start Ollama, then:

```bash
uv run python -m lumen
```

Wait for "Ready", then say "hey Jarvis" or press Enter and speak. To interrupt a reply, press Enter ("hey Jarvis" also works if the speakers are quiet). With headphones, set `voice_interrupt = true` in `config.toml` to interrupt just by talking. Ctrl+C quits and frees the GPU. Settings are in `config.toml`.

### With a phone

The phone's browser becomes the microphone, speaker and camera. Nothing is installed on it except Tailscale, which gives the page the secure address that phones require.

1. Install [Tailscale](https://tailscale.com/download) on the laptop and the phone, and sign in to the same account on both. Keep it switched on.
2. On the laptop, open a new terminal and run `tailscale serve --bg 8765` ([details](https://tailscale.com/kb/1312/serve)). The first time, it may give you a link to turn on HTTPS. It then prints an address such as `https://laptop.something.ts.net`.
3. Put that address in `config.toml` as `phone_url`.
4. Start Lumen with the command below, and scan the QR code with the phone. Without `phone_url` there is no QR code, only a link for this computer.

```bash
uv run python -m lumen --phone
```

`--phone --pair` adds another phone. `--unpair` disconnects and forgets all of them.

### Voice

Setup ends by letting you hear Lumen's voices and pick one. To change it later:

```bash
uv run python -m lumen.voices
```

## License

Copyright (C) 2026 Syed Junaid K

Lumen is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It comes with no warranty. See [LICENSE](LICENSE).

The models and packages it downloads have their own licenses, listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Two of them, the `lessac` Piper voice and the "hey Jarvis" wake word, don't allow commercial use. `config.toml` is set to a voice that does.
