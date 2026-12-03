# 01 Architecture

## The short version

One Python process runs on the laptop. This is the "hub". Clients are the laptop's own mic, speaker and camera, or a phone's browser. They only capture and play media. All the thinking happens in the hub.

```mermaid
flowchart LR
    subgraph Clients
        L["Laptop mode<br/>sounddevice + OpenCV"]
        P["Phone mode<br/>browser page over HTTPS"]
    end

    subgraph Hub["Hub: one Python process"]
        WS["FastAPI + WebSocket"]
        EARS["Ears<br/>Silero VAD, openWakeWord,<br/>Moonshine STT (CPU)"]
        BRAIN["Brain<br/>rule router + LLM fallback"]
        EYES["Eyes<br/>RF-DETR + DINOv2 (Intel iGPU)"]
        MOUTH["Mouth<br/>Piper TTS (CPU)"]
        MEM[("Memory<br/>SQLite")]
    end

    OLLAMA["Ollama<br/>Qwen3-VL 2B (NVIDIA GPU)"]

    L <--> WS
    P <--> WS
    WS --> EARS --> BRAIN
    BRAIN <--> OLLAMA
    BRAIN <--> EYES
    BRAIN <--> MEM
    BRAIN --> MOUTH --> WS
```

Ollama runs as its own background service, which it does by default on Windows. The hub talks to it over `http://127.0.0.1:11434`. Everything else lives inside the hub process.

## Components

| Module | Job | Runs on | Loaded |
|---|---|---|---|
| `server.py` | FastAPI app, WebSocket endpoint, serves the phone page, pairing | CPU | at start |
| `devices.py` | Laptop mic, speaker and webcam adapters | CPU | at start in laptop mode |
| `config.py` | `config.toml` loading, hardware profiles | CPU | at start |
| `audio.py` | Pre-roll buffer, Silero VAD, endpointer, openWakeWord, Moonshine STT (Whisper base for non-English) | CPU | at start (needed for every turn) |
| `router.py` | Keyword rules, then a JSON-schema LLM call for anything the rules miss (docs/08 D2) | CPU, GPU for the fallback | at start |
| `brain.py` | Ollama streaming chat, sentence splitting, conversation history | NVIDIA GPU via Ollama | Ollama model warmed at start |
| `vision.py` | Frame requests, detector, DINOv2 embeddings, spatial words | Intel iGPU via OpenVINO | compiled in the background after start, unloaded after 5 min idle |
| `speech.py` | Piper TTS (Kokoro optional), playback queue, barge-in | CPU | at start |
| `memory.py` | Facts, reminders, taught objects, FTS5 search | disk | at start (SQLite is cheap) |
| `bench.py` | Per-stage timing and resource sampling | CPU | only when run |

## Process and thread model

The hub is a single asyncio event loop. That keeps it small and easy to reason about. The loop itself does no heavy work. It moves bytes and makes decisions.

Heavy model calls (STT, TTS, detector, embeddings) go to a `ThreadPoolExecutor` with 3 workers. CTranslate2, ONNX Runtime and OpenVINO all release the GIL while they compute, so threads give real parallelism and you avoid the cost of copying audio and frames between processes. The Ollama call is plain async HTTP streaming, so it doesn't need a thread.

There are three reasons not to use multiprocessing or microservices here. Each extra process would load its own copy of the runtime libraries (hundreds of MB each). Every frame would get serialized on the way across. And a single student-built app doesn't need the fault isolation.

Rules that keep this model healthy:

- Every queue between stages has a fixed size. The audio-in queue holds about 2 s of audio and drops the oldest chunk when full. The frame queue holds 1 frame. The TTS queue holds a few sentences and is cleared on barge-in.
- Each turn gets one `asyncio.Task`. Barge-in cancels it, and cancelling closes the Ollama HTTP stream, which stops generation on the GPU.
- Only one conversation turn runs at a time. A second client can connect, but its turns wait. This is a personal assistant, not a server for many users.

## A voice turn, step by step

```mermaid
sequenceDiagram
    participant C as Client (mic/speaker)
    participant A as audio.py
    participant B as brain.py
    participant O as Ollama
    participant S as speech.py

    C->>A: 32 ms PCM chunks (16 kHz mono)
    A->>A: VAD gate, then wake word (or push-to-talk)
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
    C->>A: user starts talking again (barge-in)
    A->>B: cancel turn
    B->>S: clear queue, stop playback
```

Two details matter most for speed. Speech starts after the first sentence instead of the full reply. And the pre-roll buffer keeps the last 1.5 s of audio, so the first word after the wake word isn't cut off.

## A vision question

Clients never stream video continuously. The hub asks for a frame only when it needs one. That one choice saves most of the bandwidth, CPU and battery a video assistant would otherwise burn.

1. The user asks, "What's in front of me?"
2. The brain calls the `look` tool.
3. The hub sends `{"type": "frame_request"}` to the active client.
4. The client grabs one frame, scales it so the long side is at most 640 px, encodes it as JPEG at quality 80, and sends it (about 50 KB). Ollama resizes images itself, so bigger frames cost bandwidth and gain nothing (docs/08 D8).
5. The brain passes the frame to Qwen3-VL with the question. The answer streams to TTS as usual.

Guide mode is the exception. It's a continuous "tell me when you see my keys" mode, which asks for frames at 1 to 2 fps and skips frames that haven't changed. See [docs/04](04-vision-and-custom-objects.md).

## The brain

### Fast paths first

Before calling the LLM, `brain.py` checks the transcript against a small table of regexes for commands that don't need any intelligence. That covers stop, pause listening, volume, repeat that, time and date, and battery. These answer in about 10 ms and never touch the GPU. Keep this table short. It exists to skip the LLM for the most common commands, not to replace it.

### Router, not native tool calling

Measured on this laptop, Qwen3-VL 2B picked the right tool through Ollama's native tool calling in only 2 of 6 cases. It usually answered in text instead of calling a tool (docs/08 D2). So `router.py` decides instead. About 15 keyword rules handle the common phrasings ("where did I leave my", "read", "remember that", "in front of me"). Anything they miss goes to one short JSON-schema call on the same model (`format` with an enum of actions, 182 ms measured). Whatever is still unclear becomes normal chat. The router has to reach 90% accuracy on a 100-utterance labelled set before Phase 1 is done.

| Action | What it does | Cost |
|---|---|---|
| `look(question)` | Gets a frame and asks the VLM about it | 1 frame + VLM prefill with image, about 1.5 to 3 s |
| `read_text()` | Gets a frame and asks the VLM to transcribe the text. Falls back to RapidOCR for long pages. | about 2 to 4 s |
| `find_object(name)` | Detector + taught-object matcher, returns spatial words | about 100 to 300 ms, no LLM image call if found |
| `teach_object(name)` | Starts teach mode (5 s capture) | about 6 s, iGPU/CPU only |
| `remember(text)` / `recall(query)` | Writes or searches memory | milliseconds |
| `set_reminder(when, text)` / `list_reminders()` | Reminder rows in SQLite, checked by a 30 s timer | milliseconds |
| `forget(query)` | Deletes matching memory (asks for confirmation) | milliseconds |

`find_object` answers without the VLM whenever it can. The VLM is only used for open-vocabulary objects that are neither in the detector's classes nor taught (see docs/04).

### Model providers

The brain has two backends, picked by `provider` in `config.toml` (docs/08 D17):

| Provider | Talks to | Used for |
|---|---|---|
| `ollama` (default) | `http://127.0.0.1:11434/api/chat`, native API | Everything. Fully offline. |
| `openai` | Any OpenAI Chat Completions endpoint at `api_base`: OpenAI, Gemini or Anthropic through their OpenAI-compatible endpoints, OpenRouter, Groq, Mistral, or a local LM Studio / llama.cpp / vLLM server | Chat. Camera questions only if `cloud_images = true`, otherwise they still go to local Qwen3-VL. |

With `openai` selected, local Ollama stays loaded as the fallback. A failed or slow cloud call (no first token within 3 s) is answered locally, and Lumen says so once. The router's JSON fallback always runs locally. Both backends share the prompt, the history and the sentence splitter, so only the request body and the stream parser differ.

### Prompt and history

The system prompt is fixed text of about 300 tokens. It never changes between turns, which lets Ollama reuse the cached prefix (see docs/03). History keeps the last 6 turns in full. Older turns get folded into a running summary, or are dropped when the model is idle. Images are never kept in history; only the text answer about them is.

Spoken replies are capped with `num_predict` (about 200 tokens), and the system prompt asks for short answers. People don't want a 400-word spoken essay anyway.

## Clients

### Laptop mode

`devices.py` uses `sounddevice` for mic input and speaker output, at 16 kHz mono in, and mono out at the voice's own rate (22,050 Hz for the Piper lessac voice, 24,000 Hz for Kokoro). It uses OpenCV for the webcam. The webcam opens on the first frame request and closes after 60 s with no requests. Opening a webcam on Windows takes 0.5 to 1 s, which is acceptable once per vision session. It also means the camera LED is off when nobody is using it.

Laptop speakers feed straight back into the laptop mic. Options, from cheapest up:

1. Headphones. This fully solves it.
2. Half-duplex: while TTS is playing, raise the VAD threshold so only loud, close speech counts as barge-in.
3. An echo canceller such as `speexdsp` (AEC). Add it only if 1 and 2 don't work for your users.

### Phone mode

The hub serves a static page from `web/` (plain HTML and JS, no framework). The phone opens it over HTTPS, because browsers only allow camera and mic access in a secure context.

| Need | Solution |
|---|---|
| HTTPS on the LAN | Tailscale: `tailscale serve` gives the hub a real certificate on its `*.ts.net` name. It also works away from home through a WireGuard tunnel. Alternative: `mkcert` with its root CA installed on the phone. |
| Pairing | The laptop shows a QR code with a one-time token that expires in 2 minutes. Details in docs/05. |
| Mic capture | `getUserMedia({audio: {echoCancellation: true, noiseSuppression: true}})`, then an AudioWorklet that resamples to 16 kHz mono Int16 and sends 32 ms chunks. The phone's own echo canceller handles speaker feedback. |
| Playback | An AudioWorklet that plays Int16 chunks at the rate the hub announces in `ready`, with a small jitter buffer of about 100 ms |
| Camera | A `<video>` element bound to `getUserMedia({video: {facingMode: "environment"}})`. On a frame request, draw to a canvas at 640 px max and send `toBlob("image/jpeg", 0.8)`. |
| Screen reader | Large buttons with ARIA labels, test with TalkBack and VoiceOver. Push-to-talk is a full-screen button. |

### WebSocket protocol

One WebSocket per client at `/ws`. Text frames carry JSON control messages. Binary frames carry media, with the first byte giving the type.

| Direction | Frame | Content |
|---|---|---|
| client to hub | binary `0x01` + PCM | 512 samples Int16 at 16 kHz (32 ms, 1024 bytes) |
| client to hub | binary `0x02` + JPEG | one camera frame, only in reply to `frame_request` |
| hub to client | text | `{"type": "ready", "tts_rate": 22050}` after `hello` is accepted |
| hub to client | binary `0x81` + PCM | TTS audio, Int16 at `tts_rate` |
| hub to client | text | `{"type": "frame_request", "id": 7}` |
| hub to client | text | `{"type": "state", "value": "listening" \| "thinking" \| "speaking" \| "idle"}` |
| hub to client | text | `{"type": "stop_audio"}` on barge-in |
| client to hub | text | `{"type": "ptt", "down": true}` for push-to-talk |
| client to hub | text | `{"type": "hello", "device_key": "...", "caps": {"camera": true}}` |

Bandwidth: mic audio is 32 KB/s up. TTS is about 44 KB/s down while speaking. Frames are about 50 KB each, only on request. This is light even on weak Wi-Fi.

## Memory

All of this is SQLite (stdlib `sqlite3`) in `data/memory.db`, with WAL mode on.

| Table | Columns |
|---|---|
| `facts` | `id, text, created_at (ISO 8601 UTC), source ("voice" \| "image")` plus an FTS5 index on `text` |
| `reminders` | `id, due_at (ISO 8601 UTC), text, done` |
| `objects` | `id, name, created_at` |
| `object_vectors` | `object_id, vector (BLOB, 384 x float16)` |
| `devices` | `id, name, key_hash, created_at, revoked` |

`recall` starts with FTS5 keyword search, which comes free in SQLite. Only add a text embedding model if keyword search measurably misses things people ask for. That keeps one more model out of RAM.

## Planned folder layout

```
GenAI/
  AGENTS.md  CLAUDE.md  README.md
  pyproject.toml  uv.lock  config.toml
  docs/
  lumen/
    __main__.py     start hub, pick laptop or phone mode
    config.py       config.toml + hardware profiles
    server.py       FastAPI app, /ws, static files, pairing
    devices.py      laptop mic/speaker/camera
    audio.py        pre-roll, VAD, endpointer, wake word, STT
    router.py       keyword rules + JSON-schema fallback
    brain.py        Ollama streaming, sentence splitter, history
    vision.py       frames, detector, embeddings, spatial words
    speech.py       TTS, sentence splitter, playback queue
    memory.py       SQLite tables and queries
    bench.py        stage timings + resource sampling
  web/              index.html, app.js, mic-worklet.js, play-worklet.js
  scripts/
    setup_models.py download + hash-check models, export ONNX/OpenVINO
    train_detector.py   Stage B fine-tuning (optional)
  tests/
  data/             gitignored: memory.db, objects/, logs/
```

That's about ten source files. Resist splitting further until a file passes roughly 400 lines.

## Configuration

`config.toml` holds only values that differ between machines or users:

```toml
profile = "laptop-4gb"        # see docs/02
language = "en"               # fixed language skips Whisper's detection step
wake_word = true              # false = push-to-talk only
voice = "af_heart"            # Kokoro voice id
direction_style = "clock"     # "clock" or "words"
bind = "tailscale"            # "localhost" | "lan" | "tailscale"

# Optional API brain (docs/08 D17). Leave provider = "ollama" to stay fully offline.
provider = "ollama"           # "ollama" | "openai"
api_base = ""                 # e.g. "https://openrouter.ai/api/v1"; https required unless localhost
api_model = ""                # the provider's model id
api_key_env = "LUMEN_API_KEY" # name of the environment variable holding the key; the key itself never goes here
cloud_images = false          # send camera frames to the API provider
cloud_memory = false          # send stored facts to the API provider (Phase 6)
```

Everything else (thread counts, timeouts, model tags) comes from the profile table in docs/02, which is in code.
