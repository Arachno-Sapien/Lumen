# Lumen

A private voice and vision assistant that runs entirely on your own laptop. You talk to it, show it things through the laptop webcam or your phone's camera, and it answers out loud. By default, no audio, image or text leaves your devices ([how that is checked](docs/05-privacy-and-security.md#staying-offline)). If you want a stronger model, you can opt in to an API provider (OpenAI-compatible: OpenAI, Gemini, Anthropic, OpenRouter, Groq and others). Camera images and memories still stay local unless you allow them.

Lumen is a working name. Rename it whenever you like.

Status on 25 December 2026: Phases 0 to 6 are built, and most of Phase 7 (accessibility and battery), including a window that needs no terminal. Talking, timers, camera questions, the window and the phone page have been used for real on one laptop and one Android phone, by one person. Finding, teaching and memory pass their automated tests but haven't had daily use. Teaching personal objects is a prototype that misses its accuracy target. [docs/09](docs/09-research-foundation.md#4-status-of-every-part) lists the status of every part, and [docs/08](docs/08-development-plan.md) has the plan and the reasoning.

Still to come: better recognition of taught objects, checks with screen readers, and a study with people it's meant for. Battery use wasn't measured, because the reference laptop's battery is too worn to give a fair number.

## What it does

| Say | What happens |
|---|---|
| "Hey Lumen, ..." or press the lamp | Lumen listens and replies out loud. "Hey Jarvis" works too, and also interrupts a reply. |
| "What's in front of me?", "Is the door open?" | Takes one picture and describes it |
| "Read this for me" | Reads printed text aloud |
| "Where is the remote?", "Guide me to the chair" | Finds it and says where, or keeps looking and updates the direction |
| "This is my insulin pen" | Learns to recognise your own things from 5 seconds of video (prototype) |
| "Remember that my locker code is 4512" | Reads it back and saves it if you say yes |
| "What's my locker code?", "What do you remember?" | Repeats your notes in your own words |
| "Remind me to call Ali at five" | Speaks up at that time, while Lumen is running |
| "Set a timer for five minutes", "How much time is left?" | Counts down and says when it's done |
| "Wake me up at six thirty", "Cancel my alarm" | Alarms, also only while Lumen is running |
| "Add milk to my shopping list", "What's on my shopping list?" | Simple lists, kept as notes |
| "Repeat that", "Louder", "Speak more slowly", "How much battery is left?" | Small things that save reaching for the laptop |
| "Forget that", "Forget everything" | Deletes notes, after checking with you |
| "What can you do?" | A short spoken introduction. It also plays the first time Lumen starts. |
| "What time is it?", "Pause listening", "Stop looking" | Instant commands, no AI involved |

If you ask for something it can't do, such as playing music, calling someone or checking the weather, it says so. It also can't call for help: "Call an ambulance" gets the emergency number, at once.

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
| [01 Architecture](docs/01-architecture.md) | Components, data flow, process model, dashboard, phone page, actions, folder layout |
| [02 Models and hardware](docs/02-models-and-hardware.md) | Every model choice with size, license, device and alternatives. Hardware profiles. |
| [03 Optimization](docs/03-optimization.md) | Resource budgets and the rules that keep the app light. Read this before writing code. |
| [04 Vision and custom objects](docs/04-vision-and-custom-objects.md) | Detection, the VLM, spatial descriptions, teach mode, fine-tuning |
| [05 Privacy and security](docs/05-privacy-and-security.md) | Threat model, data handling, pairing, safety rules for accessibility |
| [06 Roadmap and evaluation](docs/06-roadmap-and-evaluation.md) | Build phases, acceptance numbers, testing, what to measure for a report |
| [07 Agent skills](docs/07-agent-skills.md) | Skills and tools a coding agent can use to build this, and how to vet them |
| [08 Development plan](docs/08-development-plan.md) | Measured results, every decision with its evidence, phase plan, budgets |
| [09 Research foundation](docs/09-research-foundation.md) | For the paper: motivation, research questions, theory behind every phase, results so far, evaluation protocol, limitations |
| [10 References](docs/10-references.md) | Every cited paper, standard and project with links. BibTeX in [references.bib](docs/references.bib) |
| [Results](docs/results/) | Raw per-turn timings of the rehearsals and the live sessions |
| [Phase 1 implementation plan](docs/superpowers/plans/2026-12-03-phase1-voice-loop.md) and [fixes](docs/superpowers/plans/2026-12-03-phase1-fixes.md) | Task-by-task, test-first plans for the voice loop |
| [AGENTS.md](AGENTS.md) | Rules every coding agent must follow in this repo |

## Stack

Python 3.12 (managed with uv), Ollama 0.40+ running Qwen3-VL 2B, Moonshine STT (Whisper base for other languages), Silero VAD, openWakeWord, Piper TTS, RF-DETR Nano and DINOv2 small on the Intel iGPU through OpenVINO, SQLite encrypted with SQLCipher, and Starlette with WebSockets for the window and the phone page.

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
8. puts a Lumen icon on your desktop

Then, in Windows Settings > System > Display > Graphics, set your browser and code editor to "Power saving", so they stay off the NVIDIA GPU.

If something seems slow, `uv run python -m lumen.bench` measures every part.

## Running it

Double-click the **Lumen** icon that setup put on your desktop. No terminal is needed. Lumen opens in its own window and starts Ollama if it isn't running. The first time, it introduces itself.

Press the lamp or say "hey Lumen", then speak. You can say it all in one breath: "Hey Lumen, what time is it?" The lamp fills with light while Lumen talks. Press it again, or press Stop talking, to interrupt.

| Page | What you can do there |
|---|---|
| Conversation | Read what was said, type instead of speaking, and see the last picture with the thing Lumen found outlined |
| Memory | Add and delete notes, reminders and the things you've taught it, and watch timers count down |
| Phone | Connect your phone and pair it with a code, step by step |
| Settings | Voice, loudness and speed, wake words, how long Lumen waits, how it gives directions |
| Health | Whether the language model is running, how fast answers are, memory and battery |

Closing the window closes Lumen, unless your phone is connected. To keep it listening, minimise the window. Reminders are only spoken while Lumen is open.

If the icon is missing, run setup again, or start the window with:

```bash
uv run python -m lumen --app
```

### In a terminal

For development, Lumen also runs without a window. Say "hey Lumen" or press Enter to talk, and Ctrl+C to quit. Add `--debug` to log what was said.

```bash
uv run python -m lumen
```

Settings are in `config.toml`, the same ones the Settings page changes. If you work on the code, leave your own settings out of your commits. On battery, Lumen looks around less often in guide mode and frees memory sooner.

### With a phone

The phone's browser becomes the microphone, speaker and camera. While it's connected, Lumen uses the phone and closes the laptop's microphone. When you close the page on the phone, the laptop takes over again.

Open the Phone page in Lumen's window and follow its three steps:

1. Install [Tailscale](https://tailscale.com/download) on the laptop and the phone, and sign in to the same account on both. It gives the page the secure address that phones require.
2. Press **Connect with Tailscale**. The first time, Tailscale asks you to approve it in the browser.
3. Press **Show pairing code** and scan it with the phone within two minutes. On the phone, press Start and allow the microphone.

After that, open the same address on the phone whenever Lumen is running. **Forget all paired phones** disconnects every phone.

In a terminal, the same things are `tailscale serve --bg 8765` ([details](https://tailscale.com/kb/1312/serve)), `uv run python -m lumen --phone --pair`, and `--unpair`.

Only devices on your own Tailscale network can open the page. Turning on HTTPS does put the laptop's Tailscale name in a public list of certificates, so rename the laptop in Tailscale first if its name is personal.

| Problem | Try |
|---|---|
| "I can't reach my language model" | Ollama has stopped. Open the Health page and press **Start it**. |
| "localhost refused to connect" on the phone | That link only works on the laptop. Scan the code on the Phone page instead. |
| **Show pairing code** can't be pressed | Do step 2 first. If it stays grey, check that Tailscale is open and signed in. |
| "This phone isn't paired" | The code is older than two minutes or was already used. Show a new one. |
| No microphone in Brave | Allow it in the site settings, or use Chrome. |
| "Another copy of Lumen is running in a terminal" | Close the other one with Ctrl+C, then open Lumen again. |

### Voice

Setup lets you hear Lumen's voices and pick one. Change it later on the Settings page, or with:

```bash
uv run python -m lumen.voices
```

## License

Copyright (C) 2026 Syed Junaid K

Lumen is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It comes with no warranty. See [LICENSE](LICENSE).

The models and packages it downloads have their own licenses, listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Two of them, the `lessac` Piper voice and the "hey Jarvis" wake word, don't allow commercial use. `config.toml` is set to a voice that does.
