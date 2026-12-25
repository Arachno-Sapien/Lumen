# Lumen

A private voice and vision assistant that runs entirely on your own laptop. You talk to it, show it things through the laptop webcam or your phone's camera, and it answers out loud. By default, no audio, image or text leaves your devices ([how that is checked](docs/05-privacy-and-security.md#staying-offline)). If you want a stronger model, you can opt in to an API provider (OpenAI-compatible: OpenAI, Gemini, Anthropic, OpenRouter, Groq and others). Camera images and memories still stay local unless you allow them.

Lumen is a working name. Rename it whenever you like.

Status on 25 December 2026: Phases 0 to 6 are built, and most of Phase 7 (accessibility and battery). The voice part has been used in real conversations, and the phone page works on a real Android phone. Finding, teaching and memory pass their automated tests but haven't had daily use. Teaching personal objects is a prototype that misses its accuracy target. [docs/09](docs/09-research-foundation.md#4-status-of-every-part) lists the status of every part, and [docs/08](docs/08-development-plan.md) has the plan and the reasoning.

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
| "What can you do?" | A short spoken introduction. It also plays the first time Lumen starts. |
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

You need Windows 11, [uv](https://docs.astral.sh/uv/getting-started/installation/), [Ollama](https://ollama.com/download) 0.40 or newer (running), about 10 GB of free disk space and an internet connection for the downloads.

```bash
uv sync
```
```bash
uv run python scripts/setup_models.py
```

The second command does the rest, and it's safe to run again if it stops halfway:

1. checks your Ollama version
2. prepares the two vision models (the slowest step the first time)
3. has Ollama download the model that answers questions, about 2 GB
4. downloads and checks the speech, wake word and voice models
5. tells you whether the phone page is ready
6. offers to save the recommended Ollama settings, and changes nothing unless you type `y` ([what they do](docs/03-optimization.md#gpu-ollama-settings))
7. plays Lumen's voices so you can pick one

Then, in Windows Settings > System > Display > Graphics, set your browser and code editor to "Power saving", so they stay off the NVIDIA GPU.

If something seems slow, `uv run python -m lumen.bench` measures every part.

## Running it

Start Ollama, then:

```bash
uv run python -m lumen
```

The first time, Lumen introduces itself. After that, wait for "Ready", then say "hey Jarvis" or press Enter and speak. To interrupt a reply, press Enter ("hey Jarvis" also works if the speakers are quiet). With headphones, set `voice_interrupt = true` in `config.toml` to interrupt just by talking. Ctrl+C quits and frees the GPU. Settings are in `config.toml`.

On battery, Lumen looks around less often in guide mode and frees memory sooner. Nothing to set.

### With a screen, on this computer

The same page the phone uses also works in the laptop's browser. It shows whether Lumen is listening, thinking or speaking, the conversation in text, and the camera picture while the camera is on.

```bash
uv run python -m lumen --phone --pair
```

Open the `http://localhost:8765/...` link it prints, press Start and allow the microphone. No Tailscale needed.

### With a phone

The phone's browser becomes the microphone, speaker and camera. Nothing is installed on it except Tailscale, which gives the page the secure address that phones require.

1. Install [Tailscale](https://tailscale.com/download) on the laptop and the phone, and sign in to the same account on both. Keep it switched on.
2. On the laptop, open a new terminal and run the command below ([details](https://tailscale.com/kb/1312/serve)). The first time, it may give you a link to turn on HTTPS. Open it, approve, and run the command again. You only do this once.

```bash
tailscale serve --bg 8765
```

3. Start Lumen and scan the QR code with the phone within two minutes. Lumen finds the address by itself.

```bash
uv run python -m lumen --phone --pair
```

4. On the phone, press Start and allow the microphone. The camera asks for permission the first time you need it.

Next time, leave out `--pair` and open the same address on the phone. `--unpair` disconnects and forgets every phone.

Only devices on your own Tailscale network can open the page. Turning on HTTPS does put the laptop's Tailscale name in a public list of certificates, so rename the laptop in Tailscale first if its name is personal.

| Problem | Try |
|---|---|
| "I can't reach my language model" | Ollama isn't running. Its window can be open while its server has stopped, for example after a failed update. Quit it from the tray icon near the clock and open it again. Lumen can stay open. |
| "localhost refused to connect" on the phone | You opened the link meant for this computer. Do step 2, then start Lumen again and scan the new code. |
| No QR code | Tailscale isn't serving the page. Run `tailscale serve status`. |
| "This phone isn't paired" | The code is older than two minutes or was already used. Start again with `--pair`. |
| No microphone in Brave | Allow it in the site settings, or use Chrome. |

### Voice

Setup ends by letting you hear Lumen's voices and pick one. To change it later:

```bash
uv run python -m lumen.voices
```

## License

Copyright (C) 2026 Syed Junaid K

Lumen is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It comes with no warranty. See [LICENSE](LICENSE).

The models and packages it downloads have their own licenses, listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Two of them, the `lessac` Piper voice and the "hey Jarvis" wake word, don't allow commercial use. `config.toml` is set to a voice that does.
