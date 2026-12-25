# Instructions for coding agents

This file is for any coding agent (Claude Code, Codex, Cursor, Copilot, Gemini CLI) working in this repo. Read [README.md](README.md) and [docs/03-optimization.md](docs/03-optimization.md) before writing code. This project only works if it stays inside its resource limits, so those come first.

## Hard limits on the reference laptop

These are pass/fail. A change that breaks one does not get merged.

| Limit | Value |
|---|---|
| NVIDIA VRAM used by the app (Ollama included) | 3.6 GB max, out of 4 GB |
| System RAM used by the app plus Ollama | 6 GB max |
| CPU while idle and listening | under 5% of total CPU |
| Voice reply: user stops talking to first audio | p50 under 1.5 s, p95 under 2.5 s |
| Vision reply: question to first audio | p50 under 4 s |
| Network calls at runtime | With the default config: none outside the LAN or Tailscale. The only exception is an API brain provider the user has explicitly configured (docs/08 D17), and images and memory still stay local unless the user opts in. Models download only in the setup script. |

## Rules

1. Use Python 3.12, managed with `uv`. Do not move to 3.13+ until every dependency in `uv.lock` ships Windows wheels for it.
2. Run as one process with asyncio. Run blocking model calls in a thread pool, because CTranslate2, ONNX Runtime and OpenVINO release the GIL. Don't add microservices, message brokers or containers.
3. Only the Ollama brain model uses the NVIDIA GPU. Do not load PyTorch CUDA models at runtime. Never load two LLMs at once.
4. Runtime inference uses ONNX Runtime, OpenVINO or CTranslate2. PyTorch is allowed only in `scripts/` for training and export.
5. Load models lazily, on first use, never at import time. Vision models unload after their idle timeout (see docs/03).
6. Set thread counts explicitly, following the thread budget in docs/03. Never leave a library on its default, which grabs all 16 threads.
7. Camera frames and audio stay in memory. Teach mode stores vectors in the encrypted database, never pictures. Tests and scripts never open the real webcam or microphone.
8. Every queue is bounded. When a queue is full, drop the oldest frame or audio chunk. Never let a backlog build up.
9. Any new model or pipeline stage gets a line in `lumen/bench.py` and a measured number in docs/02 before merge. Any new model, package or tool gets a row in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) in the same commit. Don't add anything that can't be combined with GPL-3.0-or-later.
10. Answers about medicine, obstacles, traffic or money state how confident the model is. See docs/05.
11. Keep the code small. No interface with only one implementation, no plugin system, no config option for a value that never changes. Call Ollama's HTTP API directly with `httpx`. API providers use the same `httpx` client with the OpenAI Chat Completions format, so there are exactly two brain backends and no vendor SDKs. Don't add LangChain, LlamaIndex or LiteLLM.
12. Tests go in `tests/`, one file per module, covering pure logic: routing, spatial words, memory and protocol parsing. Mark tests that need real models with `@pytest.mark.slow`; they're skipped by default.

## Commands

All of these work now. `bench` takes group names: `voice`, `voice-alt`, `voice-real` (your recordings), `vision`, `llm`, `llm-api` and `turns`. Slow tests need the real models: `uv run pytest -m slow`. Ollama must be 0.40 or newer and running.

```bash
uv sync
```
```bash
uv run python scripts/setup_models.py
```
```bash
uv run python -m lumen --app
```
```bash
uv run python -m lumen
```
```bash
uv run python -m lumen --phone --pair
```
```bash
uv run python -m lumen.voices
```
```bash
uv run pytest
```
```bash
uv run python -m lumen.bench
```

## Before you finish a change

- Run `uv run pytest`.
- If you touched a model, the audio path or the vision path, run the benchmark and paste the before and after numbers into the PR or commit message.
- After adding or updating a package, run `uv run pytest -m slow tests/test_privacy.py`. It loads every model and fails if anything contacts an outside host. Two libraries came with usage reporting switched on (docs/05).
- Confirm that no new runtime network call was added outside `brain.py`'s two backends. Search the diff for `http`, `requests`, `httpx` and `urllib`. API keys must never reach a log, a config file or an error message.
