# 01 Architecture

Phases 1 to 6 of this design are built, and most of Phase 7. The Status column says what has only been tested automatically.

## The short version

One Python process runs on the laptop. This is the "hub". Clients are the laptop's own mic, speaker and camera, or a phone's browser. They only capture and play media. All the thinking happens in the hub. A window on the laptop, the dashboard, shows and controls it.

```mermaid
flowchart LR
    subgraph Clients
        L["Laptop mode<br/>sounddevice + OpenCV"]
        P["Phone mode<br/>browser page over HTTPS"]
    end

    D["Dashboard window<br/>browser page on this laptop"]

    subgraph Hub["Hub: one Python process"]
        WS["Starlette + WebSocket"]
        EARS["Ears<br/>Silero VAD, openWakeWord,<br/>Moonshine STT (CPU)"]
        BRAIN["Brain<br/>rule router + LLM fallback"]
        EYES["Eyes<br/>RF-DETR + DINOv2 (Intel iGPU)"]
        MOUTH["Mouth<br/>Piper TTS (CPU)"]
        MEM[("Memory<br/>SQLite")]
    end

    OLLAMA["Ollama<br/>Qwen3-VL 2B (NVIDIA GPU)"]

    L <--> EARS
    L <--> MOUTH
    P <--> WS
    D <--> WS
    WS --> EARS --> BRAIN
    BRAIN <--> OLLAMA
    BRAIN <--> EYES
    BRAIN <--> MEM
    BRAIN --> MOUTH --> WS
```

Ollama runs as its own background service, which it does by default on Windows. The hub talks to it over `http://127.0.0.1:11434`. The dashboard starts it if it isn't running. Everything else lives inside the hub process.

## Components

| Module | Job | Runs on | Loaded | Status |
|---|---|---|---|---|
| `server.py` | Starlette app, WebSocket endpoint, serves the page, pairing, finds the Tailscale address | CPU | with `--app` or `--phone` | built, works on a real Android phone |
| `desk.py` | The dashboard's server, its settings and health checks, starting Ollama, and switching between laptop and phone | CPU | with `--app` | built, in live use |
| `devices.py` | Laptop mic, speaker and webcam adapters, battery check | CPU | at start in laptop mode | built, webcam used for eight live questions |
| `config.py` | `config.toml` loading, hardware profiles | CPU | at start | built |
| `audio.py` | Pre-roll buffer, Silero VAD, endpointer, openWakeWord, Moonshine STT (Whisper base for non-English) | CPU | at start (needed for every turn) | built |
| `router.py` | Keyword rules, then a JSON-schema LLM call for anything the rules miss (docs/08 D2) | CPU, GPU for the fallback | at start | built |
| `brain.py` | Ollama streaming chat, optional API provider, sentence splitting, conversation history | NVIDIA GPU via Ollama | Ollama model warmed at start | built |
| `vision.py` | Frame size, dark and blur checks, prompts | CPU | on use | built |
| `find.py` | Detector, DINOv2 embeddings, spatial words, fallback search with the VLM | Intel iGPU via OpenVINO | compiled in the background after start, unloaded after 5 min idle | built |
| `teach.py` | Find, guide and teach conversations | iGPU | on use | built, teaching is a prototype |
| `safety.py` | Removes claims that something is safe or that a command was carried out, adds cautions | CPU | on use | built |
| `when.py` | Spoken times and lengths of time to dates and back | CPU | on use | built |
| `speech.py` | Piper TTS, playback queue, barge-in | CPU | at start | built. A Kokoro voice is optional and not built. |
| `memory.py` | Facts, lists, reminders, timers, alarms, taught objects, FTS5 search | disk | at start (SQLite is cheap) | built |
| `bench.py` | Per-stage timing and resource sampling | CPU | only when run | built |

## Process and thread model

The hub is a single asyncio event loop. That keeps it small and easy to reason about. The loop itself does no heavy work. It moves bytes and makes decisions.

Heavy model calls (STT, TTS, the detector and embeddings) run in worker threads through `asyncio.to_thread`. VAD and the wake word are cheap enough (under 3 ms) to run in the loop itself. CTranslate2, ONNX Runtime and OpenVINO all release the GIL while they compute, so threads give real parallelism and you avoid the cost of copying audio and frames between processes. The Ollama call is plain async HTTP streaming, so it doesn't need a thread.

There are three reasons not to use multiprocessing or microservices here. Each extra process would load its own copy of the runtime libraries (hundreds of MB each). Every frame would get serialized on the way across. And a single student-built app doesn't need the fault isolation.

Rules that keep this model healthy:

- Every queue between stages has a fixed size. The audio-in queue holds about 2 s of audio and drops the oldest chunk when full. The frame queue holds 1 frame. The TTS queue holds a few sentences and is cleared on barge-in.
- Each turn gets one `asyncio.Task`. Barge-in cancels it, and cancelling closes the Ollama HTTP stream, which stops generation on the GPU.
- Only one conversation turn runs at a time, and a new question replaces the one being answered. A second phone replaces the first. This is a personal assistant, not a server for many users.

## A voice turn, step by step

```mermaid
sequenceDiagram
    participant C as Client (mic/speaker)
    participant A as audio.py
    participant B as brain.py
    participant O as Ollama
    participant S as speech.py

    C->>A: 32 ms PCM chunks (16 kHz mono)
    A->>A: VAD gate, then wake word (or lamp, Talk, Enter)
    A->>A: VAD detects ~300 ms of silence: utterance ends
    A->>A: Moonshine transcribes (CPU, ~175 ms)
    A->>B: text
    alt fast path or camera/memory action (rules match)
        B->>S: local reply or tool result, no chat call
    else normal turn
        B->>O: chat(stream=true)
        O-->>B: tokens...
        B->>S: first full sentence
        S->>C: audio for sentence 1 (while LLM keeps going)
        B->>S: next sentences
    end
    C->>A: wake word or Enter (barge-in)
    A->>B: cancel turn
    B->>S: clear queue, stop playback
```

Two details matter most for speed. Speech starts after the first sentence instead of the full reply. And the pre-roll buffer keeps the last 480 ms of audio, so the first word isn't cut off.

The two wake phrases work differently. "Hey Jarvis" is noticed by a small detector while it's being said, so it can interrupt a reply, and the phrase is cut from the audio by time. "Hey Lumen" is found in the transcript after the sentence ends, so nothing after it is lost, but it can't interrupt (docs/08 D21).

## A vision question

Clients never stream video continuously. The hub asks for a frame only when it needs one. That one choice saves most of the bandwidth, CPU and battery a video assistant would otherwise burn.

1. The user asks, "What's in front of me?"
2. The router picks `look`.
3. The hub sends `{"type": "frame_request"}` to the active client.
4. The client grabs one frame, scales it so the long side is at most 640 px, encodes it as JPEG at quality 80, and sends it (about 50 KB). Ollama resizes images itself, so bigger frames cost bandwidth and gain nothing (docs/08 D8).
5. The hub passes the frame to Qwen3-VL with the question. The answer streams to TTS as usual.

Guide mode is the exception. It's a continuous "tell me when you see my keys" mode, which asks for frames at 1 to 2 fps and skips frames that haven't changed. See [docs/04](04-vision-and-custom-objects.md).

## The brain

### Fast paths first

Before calling the LLM, `router.py` checks the transcript against a small table of regexes for commands that don't need any intelligence. That covers stop, pause and resume listening, time, date, timers, alarms, lists, repeating, loudness, speed, battery, "what can you do?", emergencies, and the things Lumen can't do. Matching takes well under 1 ms and never touches the GPU. The table has grown for a reason: a small model asked to do something it can't will say that it did (docs/09, Finding 10). Add a rule when a request needs an action or an honest no. Leave conversation to the model.

### Router, not native tool calling

Measured on this laptop, Qwen3-VL 2B picked the right tool through Ollama's native tool calling in only 2 of 6 cases. It usually answered in text instead of calling a tool (docs/08 D2). So `router.py` decides instead. Keyword rules handle the common phrasings ("where did I leave my", "read", "remember that", "in front of me"). Anything they miss goes to one short JSON-schema call on the same model (`format` with an enum of actions, 182 ms measured alone, about 450 ms inside the running app). Whatever is still unclear becomes normal chat. The target is 90% accuracy. It scores 98.2% on its 109-utterance development set and 95.2% on a second set of 42, which the rules have since been tuned on, so a fresh test set is still needed (docs/09, section 7).

The model never calls these itself. The router picks one from the user's own words, so text in a picture can't trigger an action.

| Action | What it does | Cost |
|---|---|---|
| `look(question)` | Gets a frame and asks the VLM about it | 0.9 to 1.6 s to the first sentence for a fresh image, plus opening the camera |
| `read_text()` | Gets a frame and asks the VLM to transcribe the text. RapidOCR for long pages is still planned. | about 1 s to the first line |
| `find_object(name)` | Detector + taught-object matcher, returns spatial words | 84 ms for everyday objects, about 1 s for taught ones, 0.5 to 3.6 s for anything else |
| `teach_object(name)` | Starts teach mode (5 s capture) | about 10 s including the instruction |
| `remember(text)` / `recall(query)` | Writes or searches memory | milliseconds |
| `remind(when, text)` / `list_reminders()` | Reminder rows in SQLite, spoken when due, to within a second while Lumen is running | milliseconds |
| `forget(query)` | Deletes matching memory (asks for confirmation) | milliseconds |
| `timer`, `alarm`, `time_left`, `cancel` | Kept as reminders with a fixed wording, such as "5 minute timer" | milliseconds |
| `read_list` | Reads notes such as "on my shopping list: milk" together | milliseconds |
| `repeat`, `louder`, `quieter`, `faster`, `slower`, `battery` | The last reply again, the voice's loudness and speed, the laptop's battery | milliseconds |
| `cannot` | A fixed, honest answer for what Lumen can't do, and for emergencies | none |

`find_object` answers without the VLM whenever it can. The VLM is only used for open-vocabulary objects that are neither in the detector's classes nor taught (see docs/04).

### Model providers

The brain has two backends, picked by `provider` in `config.toml` (docs/08 D17):

| Provider | Talks to | Used for |
|---|---|---|
| `ollama` (default) | `http://127.0.0.1:11434/api/chat`, native API | Everything. Fully offline. |
| `openai` | Any OpenAI Chat Completions endpoint at `api_base`: OpenAI, Gemini or Anthropic through their OpenAI-compatible endpoints, OpenRouter, Groq, Mistral, or a local LM Studio / llama.cpp / vLLM server | Chat. Camera questions only if `cloud_images = true`, otherwise they still go to local Qwen3-VL. |

With `openai` selected, local Ollama stays loaded as the fallback. A failed or slow cloud call (no first token within 3 s) is answered locally, and Lumen says so once. The router's JSON fallback always runs locally. Both backends share the prompt, the history and the sentence splitter, so only the request body and the stream parser differ.

### Prompt and history

The system prompt is fixed text of about 220 tokens. It never changes between turns, which lets Ollama reuse the cached prefix (see docs/03). History keeps the last 6 turns in full and drops older ones. (Folding them into a summary is an option if users miss the lost context.) Images are never kept in history; only the text answer about them is.

Spoken replies are capped with `num_predict` (about 200 tokens), and the system prompt asks for short answers. People don't want a 400-word spoken essay anyway.

## Clients

### Laptop mode

`devices.py` uses `sounddevice` for mic input and speaker output, at 16 kHz mono in, and mono out at the voice's own rate (22,050 Hz for the Piper lessac voice, 24,000 Hz for Kokoro). It uses OpenCV for the webcam. The webcam opens on the first frame request and closes after 60 s with no requests. Opening a webcam on Windows takes 0.5 to 1 s, which is acceptable once per vision session. It also means the camera LED is off when nobody is using it.

Laptop speakers feed straight back into the laptop mic. Options, from cheapest up:

1. Headphones. This fully solves it.
2. Half-duplex: while TTS is playing, raise the VAD threshold so only loud, close speech counts as barge-in. Tried and rejected on 24 December 2026: with laptop speakers, Lumen's own voice passes that test too, and it ended up answering itself in a loop (docs/09, Finding 5). It's now off unless `voice_interrupt = true`, which is meant for headphones.
3. Wake word or Enter to interrupt. This is the default. Everything else heard while Lumen speaks is ignored, and audio from before the interruption is dropped. Enter always works. The wake word only gets through when Lumen's voice at the mic is well below the user's.
4. An echo canceller (AEC), such as the one in WebRTC. This is the real fix for talking over Lumen on speakers, and the next thing to try. Phones already have one built into the browser (Phase 3).

### The dashboard

`python -m lumen --app`, which is what the desktop icon runs, serves `dashboard/` at `http://127.0.0.1:8766` and opens it in an Edge or Chrome window without tabs. It's plain HTML and JS, like the phone page, and it's a remote control: the sound and camera stay in the Python process.

`desk.py` has two parts. `Desk` sends the window everything it shows (state, conversation, the last picture, and every two seconds the notes, settings and health) and passes button presses to handlers in `run_loop`. `Either` stands where the microphone, speaker and camera normally are. It uses the phone while one is connected and the laptop otherwise, and it really closes the laptop's microphone when it isn't in use.

Settings take effect at once and are saved to `config.toml`. Closing the window stops Lumen after about ten seconds, so a reload doesn't, and neither does closing it while a phone is connected. Access rules are in [docs/05](05-privacy-and-security.md#the-dashboard).

### Phone mode

Built, tested in a desktop browser with synthetic media, and used on one Android phone. The hub listens on 127.0.0.1 only, and `tailscale serve` makes it reachable. Lumen reads the address from `tailscale serve status --json`, and ignores a page that was opened to the whole internet with Tailscale Funnel. The `mkcert` route wasn't built. The same page also works in the laptop's browser at `http://localhost:8765`.

The hub serves a static page from `web/` (plain HTML and JS, no framework). The phone opens it over HTTPS, because browsers only allow camera and mic access in a secure context.

| Need | Solution |
|---|---|
| HTTPS on the LAN | Tailscale: `tailscale serve` gives the hub a real certificate on its `*.ts.net` name. It also works away from home through a WireGuard tunnel. |
| Pairing | The laptop shows a QR code with a one-time token that expires in 2 minutes. Details in docs/05. |
| Mic capture | `getUserMedia({audio: {echoCancellation: true, noiseSuppression: true}})`, then an AudioWorklet that resamples to 16 kHz mono Int16 and sends 32 ms chunks. The phone's own echo canceller handles speaker feedback. |
| Playback | Web Audio buffers played back to back, at the rate the hub sends with each `speaking` state, starting about 100 ms ahead |
| Camera | A `<video>` element bound to `getUserMedia({video: {facingMode: "environment"}})`. On a frame request, draw to a canvas at 640 px max and send `toBlob("image/jpeg", 0.8)`. |
| Left and right | The page reports which way its camera points (`facingMode`). A camera facing the user swaps left and right. |
| Conversation in text | What was heard and what Lumen says, for reading back or for someone who can't hear it. Kept only in the open page, never stored. |
| Screen reader | One large button, a status line and a conversation region with headings. The status isn't announced while Lumen speaks, so the two voices don't overlap. TalkBack and VoiceOver still have to be tried. |

### WebSocket protocol

One WebSocket per client at `/ws`. Text frames carry JSON control messages. Binary frames carry media, with the first byte giving the type.

| Direction | Frame | Content |
|---|---|---|
| page to hub | text | `{"type": "hello", "token": "...", "device_key": "..."}`, first message, within 5 s |
| hub to page | text | `{"type": "ready"}`, plus `device_key` for a new phone and `online` with the model's name if an API provider answers |
| page to hub | binary `0x01` + PCM | 512 samples Int16 at 16 kHz (32 ms, 1024 bytes) |
| page to hub | text | `{"type": "ptt"}` when Talk is pressed |
| hub to page | text | `{"type": "state", "value": "listening" \| "thinking" \| "speaking", "rate": 22050}`, `rate` only with `speaking` |
| hub to page | binary `0x81` + PCM | one spoken sentence, Int16 at that rate |
| hub to page | text | `{"type": "said", "who": "You" \| "Lumen", "text": "..."}`, one line of the conversation |
| hub to page | text | `{"type": "stop_audio"}` when a reply is interrupted |
| hub to page | text | `{"type": "frame_request"}` |
| page to hub | text | `{"type": "camera", "faces_user": false}` when the camera opens, or `{"type": "camera_error"}` |
| page to hub | binary `0x02` + JPEG | one camera frame, only in reply to `frame_request` |
| hub to page | text | `{"type": "camera_off"}` |

Bandwidth: mic audio is 32 KB/s up. TTS is about 44 KB/s down while speaking. Frames are about 50 KB each, only on request. This is light even on weak Wi-Fi.

## Memory

All of this is SQLite in `data/memory.db`, encrypted with SQLCipher, with WAL mode on. The key is in Windows Credential Manager. The tables are simpler than first planned: `facts` is one FTS5 table (text, created), `reminders` has due and text, `objects` holds one vector per row, and `devices` holds key hashes. The original design is kept below for comparison.

| Table | Columns |
|---|---|
| `facts` | `id, text, created_at (ISO 8601 UTC), source ("voice" \| "image")` plus an FTS5 index on `text` |
| `reminders` | `id, due_at (ISO 8601 UTC), text, done` |
| `objects` | `id, name, created_at` |
| `object_vectors` | `object_id, vector (BLOB, 384 x float16)` |
| `devices` | `id, name, key_hash, created_at, revoked` |

`recall` starts with FTS5 keyword search, which comes free in SQLite. Only add a text embedding model if keyword search measurably misses things people ask for. That keeps one more model out of RAM.

## Folder layout

`train_detector.py` doesn't exist yet.

```
GenAI/
  AGENTS.md  CLAUDE.md  README.md
  pyproject.toml  uv.lock  config.toml
  docs/
  lumen/
    __main__.py     start hub, pick laptop or phone mode
    config.py       config.toml + hardware profiles
    desk.py         dashboard server, laptop/phone switching, starting Ollama
    server.py       Starlette app, /ws, static files, pairing, Tailscale address
    devices.py      laptop mic/speaker/camera
    audio.py        pre-roll, VAD, endpointer, wake word, STT
    router.py       keyword rules + JSON-schema fallback
    brain.py        Ollama streaming, sentence splitter, history
    vision.py       frame size, quality checks, prompts
    find.py         detector, embeddings, spatial words
    teach.py        find, guide and teach
    safety.py       cautions, and no false "done"
    when.py         spoken times and lengths of time
    speech.py       TTS, playback queue
    voices.py       hear the voices and pick one (setup, or `python -m lumen.voices`)
    memory.py       SQLite tables, notes, lists, reminders, timers and alarms
    bench.py        stage timings + resource sampling
  web/              the phone page: index.html, style.css, app.js, mic-worklet.js
  dashboard/        the laptop window: index.html, style.css, app.js, lumen.ico
  scripts/
    setup_models.py     one-command setup: models, Ollama, phone, voice, desktop icon
    export_vision.py    export RF-DETR and DINOv2 to ONNX
    record_testset.py   record your own voice commands for the WER test
    experiments.py      the synthetic-voice experiments behind docs/02 and docs/09, and the battery test
    teach_simulation.py drawn objects for testing teach mode
    collect_licenses.py license files for a bundle
    train_detector.py   Stage B fine-tuning (optional, planned)
  tests/
  data/             gitignored: memory.db, models/, logs/, testsets/, window/
```

That's 18 source files and about 4,700 lines. `__main__.py`, with the voice loop and the dashboard's buttons, has grown to about 800 lines and is the first candidate for splitting.

## Configuration

`config.toml` holds only values that differ between machines or users:

```toml
profile = "laptop-4gb"        # "laptop-4gb" | "cpu" (docs/02)
language = "en"               # "en" uses Moonshine; other codes use Whisper base
wake_word = true              # wake to "hey Jarvis"
end_silence_ms = 300          # silence before an utterance ends
voice = ""                     # "" = the profile's voice; or a Piper voice, "name" or "name:speaker"
hey_lumen = true              # wake to "hey Lumen", found by transcribing nearby speech in memory. Follows wake_word if left out
volume = 100                  # percent
speed = 100                   # percent of the voice's normal speed
voice_interrupt = false       # true = talking over Lumen stops it (headphones only)
direction_style = "clock"     # "clock" | "words"
camera_fov = 70               # how wide the camera sees, in degrees
camera_faces_user = true      # laptop webcam: its left is your right
phone_url = ""                # found by itself with Tailscale; set it only for another https proxy

# Optional API brain (docs/08 D17). Leave provider = "ollama" to stay fully offline.
provider = "ollama"           # "ollama" | "openai"
api_base = ""                 # e.g. "https://openrouter.ai/api/v1"; https required unless localhost
api_model = ""                # the provider's model id
api_key_env = "LUMEN_API_KEY" # name of the environment variable holding the key; the key itself never goes here
cloud_images = false          # send camera frames to the API provider
cloud_memory = false          # send stored facts to the API provider
```

These are the defaults. An unknown key stops the app at startup, so a typo or a pasted API key is caught. Everything else (thread counts, timeouts, model tags) comes from the profile table in docs/02, which is in code.
