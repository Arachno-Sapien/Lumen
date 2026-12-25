# 07 Agent skills for building Lumen

Research date: December 2026. Skill repos change quickly, so check each link before installing.

## What a skill is

A skill is a folder with a `SKILL.md` file: YAML front matter (name, description) plus instructions, and sometimes helper scripts. A coding agent reads only the short description until a task matches, then loads the full instructions. Anthropic released the format as an open standard, now under the Agentic AI Foundation, with the spec at agentskills.io. The open-source `skills` CLI says it installs for Claude Code, Codex, Cursor, OpenCode and about 50 other agents, so one skill works across most of them.

Installing:

```bash
npx skills add <owner>/<repo>
```
```bash
npx skills add <owner>/<repo> --skill <skill-name>
```

In Claude Code you can also add a repo as a plugin marketplace with `/plugin marketplace add <owner>/<repo>` and then `/plugin install <name>@<marketplace>`.

## Vet before you install

skills.sh itself says it can't guarantee the quality or security of every skill it lists. A skill is instructions your agent will follow and scripts it may run, so treat it like a dependency:

1. Read the whole `SKILL.md` and every script in the folder.
2. Look for network calls, `curl | sh`, credential reads, or instructions that tell the agent to skip confirmations.
3. Prefer official publishers (Anthropic, Hugging Face, Ultralytics) over unknown forks or mirrors.
4. Install only the skills you need from a big pack, not the whole pack.
5. Pin to a commit, so a later change upstream can't alter what your agent does.

## Recommended public skills, mapped to phases

| Skill or pack | Publisher | What it helps with in Lumen | Phase | Notes |
|---|---|---|---|---|
| `ultralytics/skills` (a `yolo` router skill plus model selection, datasets, training, tuning, inference and export skills) | Ultralytics (official) | Training and exporting the detector for stage B, ONNX/OpenVINO export, dataset format | 4, 8 | The skills are useful even if you pick RF-DETR, but the YOLO models themselves are AGPL-3.0 (docs/02). Install: `npx skills add ultralytics/skills` |
| `huggingface/skills`, especially `hf-llm-trainer` (`huggingface-llm-trainer` in some listings) | Hugging Face (official) | Fine-tuning a small LLM or VLM with LoRA, GGUF conversion | optional | Training runs on paid HF Jobs cloud GPUs, so your data leaves the laptop. Only use it with data that isn't private. Its `convert_to_gguf.py` helper is useful locally too. |
| `K-Dense-AI/scientific-agent-skills` (formerly `claude-scientific-skills`): `transformers`, `pytorch-lightning`, `scikit-learn` | K-Dense (community, large) | Export scripts, evaluation statistics, metrics for the report | 0, 8, evaluation | 140-ish skills. Install the three you need, not the whole pack. |
| `anthropics/skills`: `webapp-testing` | Anthropic (official) | Playwright tests for the phone page | 3 | Pairs with the fake media-device flags in docs/06 |
| `anthropics/skills`: `skill-creator` | Anthropic (official) | Writing the project skills listed below | after Phase 1 | |
| `anthropics/skills`: `mcp-builder` | Anthropic (official) | Only if Lumen's tools are ever exposed to other apps through MCP | not planned | Listed so you know it exists. Skip for v1. |
| `alirezarezvani/claude-skills`: `senior-computer-vision` | community | General detection, segmentation and ONNX/TensorRT deployment guidance | 4 | Unknown author. Read it fully before use. |
| `openai/skills` | OpenAI | Generic GitHub and CI helpers | skip | Reported as deprecated in favour of `openai/plugins`. Nothing Lumen-specific. |

Nothing turned up for Ollama, faster-whisper, Kokoro, openWakeWord, OpenVINO, or browser AudioWorklet and `getUserMedia` work. Those gaps are why the project skills below exist.

## Skills already installed on this machine (Claude Code)

These come from plugins already in your Claude Code setup. Other agents (Codex, Cursor) won't see them unless the skill folders are copied into the project's `.agents/skills/` directory.

| Phase / task | Skills | Why |
|---|---|---|
| Planning each phase | `superpowers:brainstorming`, `superpowers:writing-plans`, `superpowers:executing-plans` | Turn a phase from docs/06 into a step-by-step plan before coding |
| Keeping code small | `ponytail` | Matches AGENTS.md rule 11: no speculative abstractions |
| Writing code with tests | `superpowers:test-driven-development`, `ecc:python-testing`, `ecc:python-patterns` | Unit tests for spatial words, splitter, protocol, memory |
| The Starlette hub (Starlette is the library under FastAPI) | `ecc:fastapi-patterns`, agent `ecc:fastapi-reviewer` | WebSocket endpoint, lifespan model loading, async correctness |
| Export and training scripts | `ecc:pytorch-patterns`, `ecc:mle-workflow`, agents `ecc:pytorch-build-resolver` and `ecc:mle-reviewer` | ONNX export, NNCF quantization, stage B training |
| Performance work | `ecc:benchmark-methodology`, `ecc:benchmark-optimization-loop`, `ecc:latency-critical-systems`, agent `ecc:performance-optimizer` | The measure, change, re-measure loop in docs/03 |
| Evaluation for the report | `ecc:eval-harness`, `ecc:ai-regression-testing` | Repeatable vision and safety test sets, regression checks between model swaps |
| Phone web client | `modern-web-guidance`, `ecc:frontend-a11y`, `design:accessibility-review`, `ecc:e2e-testing` | `getUserMedia`, AudioWorklet, screen reader support, Playwright |
| Receipt parsing | `ecc:regex-vs-llm-structured-text` | Deciding what regex handles and what goes to the LLM |
| Debugging | `superpowers:systematic-debugging` | Root cause before fixes (audio glitches, VRAM spikes) |
| Security | `security-review` (built in), `ecc:security-review`, agent `ecc:security-reviewer` | Pairing, tokens, binding, the prompt-injection rules in docs/05 |
| Before calling something done | `superpowers:verification-before-completion`, `code-review` (built in) | Run the bench and tests, then review the diff |

## MCP servers that help

| Server | Use | Status here |
|---|---|---|
| Context7 | Up-to-date docs for Starlette, faster-whisper, OpenVINO, ONNX Runtime | Installed, needs sign-in through `/mcp` |
| Playwright | Driving the phone page in a real browser during development | Installed as a plugin |
| Hugging Face MCP | Searching model cards and licenses | Not installed. Optional. |

## Project skills to write (after Phase 1)

The public ecosystem doesn't cover the things that matter most here: staying inside this laptop's budget. Write these four small skills in `.agents/skills/` (readable by every agent that follows the standard) once the commands they describe exist. Writing them now would mean documenting commands that don't exist yet.

| Skill | Triggers when | Instructions |
|---|---|---|
| `lumen-bench` | Any change to a model, `audio.py`, `speech.py`, `vision.py` or `brain.py` | Run `uv run python -m lumen.bench`, compare with the measured table in docs/02, report p50/p95 changes and flag anything over budget |
| `lumen-vram-check` | Adding or changing any model | Read `nvidia-smi --query-gpu=memory.used --format=csv` with the hub idle and during a `look()` call. Refuse the change if the peak is over 3.6 GB. |
| `lumen-add-tool` | Adding a brain tool | Tool schema, the confirmation rule for data-changing tools after image turns, a unit test, and a new row in the docs/01 tool table |
| `lumen-model-swap` | Switching a model in a profile | Update `setup_models.py` with the new hash, export/convert, run the bench, update docs/02 including the license column |

Use `skill-creator` to write them. Keep each `SKILL.md` under about 100 lines.

## Where to find more

- agentskills.io: the spec and a list of supporting agents
- skills.sh: Vercel's directory and leaderboard, ranked by install counts from CLI telemetry
- Curated lists: `kodustech/awesome-agent-skills`, `travisvn/awesome-claude-skills`, `heilcheng/awesome-agent-skills`
- `sickn33/agentic-awesome-skills`: 2,600+ skills. Quality varies a lot, so vet anything from it carefully.

## Sources

- [Anthropic: donating Agent Skills to the Agentic AI Foundation](https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation)
- [agentskills.io](https://agentskills.io/) and [agentskills/agentskills on GitHub](https://github.com/agentskills/agentskills)
- [skills CLI README](https://unpkg.com/skills@1.5.9/README.md)
- [Vercel: Introducing skills](https://vercel.com/blog/introducing-skills) and [skills.sh docs](https://www.skills.sh/docs)
- [huggingface/skills](https://github.com/huggingface/skills) and [HF blog: fine-tuning with skills](https://huggingface.co/blog/hf-skills-training)
- [Ultralytics: Agent Skills](https://www.ultralytics.com/glossary/agent-skills)
- [K-Dense-AI scientific-agent-skills](https://github.com/k-dense-ai/scientific-agent-skills)
- [anthropics/skills](https://github.com/anthropics/skills)
- [openai/skills catalogue overview](https://codex.danielvaughan.com/2026/05/14/openai-skills-catalogue-codex-cli-official-curated-experimental-skill-installer/)
- [senior-computer-vision SKILL.md](https://github.com/alirezarezvani/claude-skills/blob/main/engineering-team/skills/senior-computer-vision/SKILL.md)
- [kodustech/awesome-agent-skills](https://github.com/kodustech/awesome-agent-skills), [travisvn/awesome-claude-skills](https://github.com/travisvn/awesome-claude-skills), [sickn33/agentic-awesome-skills](https://github.com/sickn33/agentic-awesome-skills)

Practical web sources used across docs/02 and docs/03. These are blogs, forums and product pages, so check them before citing one in a paper. Papers and standards are in [docs/10](10-references.md).

- [Ollama qwen3-vl library page](https://ollama.com/library/qwen3-vl) and [qwen3-vl:2b-instruct-q4_K_M](https://ollama.com/library/qwen3-vl:2b-instruct-q4_K_M)
- [Qwen3-VL 4B vs 8B VRAM guide](https://codersera.com/blog/qwen3-vl-4b-vs-qwen3-vl-8b-benchmarks-vram-guide/)
- [Ollama FAQ (environment variables)](https://docs.ollama.com/faq)
- [Kokoro vs Supertonic benchmark report](https://raw.githubusercontent.com/gauravvij/kokoro-tts-vs-supertonic-3-tts/main/results/benchmark_report.md) and [best TTS without a GPU](https://localaimaster.com/blog/best-tts-without-gpu)
- [Moonshine vs Whisper](https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/) and [parakeet.cpp on CPU](https://localai.io/blog/parakeet-cpp-asr-on-cpu/)
- [RF-DETR licensing](https://roboflow.com/model-licenses/rf-detr) and [RF-DETR vs YOLO26](https://roboflow.com/compare/rf-detr-vs-yolo26)
- [Gemma 3n on Hugging Face](https://huggingface.co/blog/gemma3n) and [Simon Willison on Gemma 3n](https://simonwillison.net/2025/Jun/26/gemma-3n/)
- [OpenVINO: working with GPUs](https://docs.openvino.ai/2024/notebooks/gpu-device-with-output.html)
- [openWakeWord README](https://raw.githubusercontent.com/dscripka/openWakeWord/HEAD/README.md)
- [DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license) and [DINOv2 Apache 2.0 re-release](https://github.com/facebookresearch/dinov2/issues/128)
- [Python 3.14 support stats on PyPI](https://discuss.python.org/t/stats-on-python-3-14-support-on-pypi/104319)
