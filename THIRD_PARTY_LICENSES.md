# Third-party licenses

Lumen's own code and documentation are licensed under the GNU General Public License, version 3 or any later version ([LICENSE](LICENSE)).

This repository contains only Lumen's own files plus the license texts in [licenses/](licenses/). It doesn't contain any third-party code or model weights. Those are downloaded by `uv` and `scripts/setup_models.py`, under their own licenses, listed here. Checked against the official project pages on 24 December 2026. This is a careful reading, not legal advice.

## Read this first: two parts are not for commercial use

| Part | Terms | What to do |
|---|---|---|
| Piper voice `en_US-lessac-medium` | Trained on the Blizzard 2013 data, whose license allows research purposes only and excludes commercial use ([model card](https://huggingface.co/rhasspy/piper-voices/raw/main/en/en_US/lessac/medium/MODEL_CARD), [data license](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html)) | Fine for coursework and research. Replace it before any commercial use, and before shipping a bundle that contains it. Two replacements are already installed: pick one of the `en_GB` voices below with `uv run python -m lumen.voices`. |
| openWakeWord pre-trained models, including "hey jarvis" | [CC BY-NC-SA 4.0](licenses/CC-BY-NC-SA-4.0.txt) | Same. The planned "hey Lumen" model (Phase 7) replaces it. |

The GPL lets anyone use Lumen's code commercially. These two downloads don't, so a commercial user has to swap them.

## In use now

Models and programs:

| Component | License | Copyright | Text |
|---|---|---|---|
| Qwen3-VL 2B Instruct | Apache-2.0 | Alibaba Cloud (Qwen team) | [Apache-2.0](licenses/Apache-2.0.txt) |
| Ollama | MIT | Ollama | [text](licenses/ollama-MIT.txt) |
| llama.cpp (inside Ollama) | MIT | The ggml authors | from its [repository](https://github.com/ggml-org/llama.cpp) |
| Moonshine base, English | MIT | 2025 Useful Sensors, Inc. (dba Moonshine AI) | [text](licenses/moonshine.txt), section 1 |
| Whisper base and small | MIT (OpenAI's code and models, and the converted files from Systran). OpenAI's Hugging Face page lists Apache-2.0. | 2022 OpenAI | [text](licenses/openai-whisper-MIT.txt) |
| Silero VAD | MIT | 2020-present Silero Team | [text](licenses/silero-vad-MIT.txt) |
| openWakeWord code and speech embedding model | Apache-2.0 | openWakeWord authors, Google | [Apache-2.0](licenses/Apache-2.0.txt) |
| openWakeWord pre-trained wake words | CC BY-NC-SA 4.0 | openWakeWord authors | [text](licenses/CC-BY-NC-SA-4.0.txt) |
| Piper voice `lessac` | research use only, see above | Voice Factory International, Lessac Technologies (training data) | links above |
| Piper voice `en_GB-vctk-medium` (optional) | CC BY 4.0. Credit the authors when you share it or its recordings. | CSTR VCTK Corpus, University of Edinburgh ([source](https://datashare.ed.ac.uk/handle/10283/3443)). Tuned from a voice trained on NVIDIA's Hi-Fi TTS data, also CC BY 4.0. | [text](licenses/CC-BY-4.0.txt) |
| Piper voice `en_GB-northern_english_male-medium` (optional) | CC BY-SA 4.0. Credit the authors, and share adapted versions under the same license. | OpenSLR 83 dataset ([source](https://www.openslr.org/83/)) | [text](licenses/CC-BY-SA-4.0.txt) |
| Kokoro-82M (optional voice, used in benchmarks) | Apache-2.0 | hexgrad | [Apache-2.0](licenses/Apache-2.0.txt) |
| RF-DETR Nano (benchmarks now, app in Phase 4) | Apache-2.0 | 2025 Roboflow, Inc. | [Apache-2.0](licenses/Apache-2.0.txt) |
| DINOv2 small (benchmarks now, app in Phase 5) | Apache-2.0 | Meta Platforms, Inc. and affiliates | [Apache-2.0](licenses/Apache-2.0.txt) |
| COCO test photo `000000039769.jpg` | The COCO annotations are CC BY 4.0, but the photos belong to their Flickr authors | the photographer | Used locally for benchmarks. Don't redistribute it or print it in the paper without checking its own license. |

Python packages Lumen asks for directly:

| Package | License |
|---|---|
| piper-tts | GPL-3.0-or-later |
| faster-whisper, useful-moonshine-onnx, kokoro-onnx, onnxruntime, sounddevice | MIT |
| openvino, opencv-python-headless, openwakeword | Apache-2.0 |
| httpx, numpy, psutil, nvidia-ml-py | BSD-3-Clause (numpy also includes parts under 0BSD, MIT, Zlib and CC0) |

Packages those bring in that have more than a simple permissive license:

| Package | License | Note |
|---|---|---|
| phonemizer | GPL-3.0-or-later | comes with kokoro-onnx |
| espeak-ng (inside espeakng-loader and piper-tts) | GPL-3.0-or-later | the loader itself is MIT |
| av (PyAV) | BSD-3-Clause | its Windows build includes FFmpeg with x264 and x265, which are GPL-2.0-or-later |
| opencv-python-headless | Apache-2.0 | includes FFmpeg under LGPL-2.1, see its `LICENSE-3RD-PARTY.txt` |
| soxr | LGPL-2.1-or-later | |
| certifi | MPL-2.0 | |
| tqdm | MPL-2.0 and MIT | |

Everything else in `uv.lock` for running the app is MIT, BSD, Apache-2.0, ISC or PSF.

Why GPL-3.0-or-later for Lumen: piper-tts, phonemizer and espeak-ng are GPL-3.0-or-later. Shipping Lumen together with them means the whole has to be under compatible terms. Apache-2.0, MIT, BSD, ISC, MPL-2.0 and LGPL code can all be combined with GPL version 3.

## Planned

Checked now, so there are no surprises later. Check again when each one is added, because licenses change.

| Phase | Component | License | Works with Lumen |
|---|---|---|---|
| 1 or later | Moonshine streaming models, any language (`moonshine-voice`) | MIT | yes |
| later | Older non-streaming Moonshine models for Arabic, Japanese, Korean, Mandarin, Spanish, Ukrainian and Vietnamese | Moonshine Community License, non-commercial ([text](licenses/moonshine.txt), section 2) | avoid, use the streaming models |
| 2 | RapidOCR, with PaddleOCR models | Apache-2.0 | yes |
| 3 | FastAPI | MIT | yes |
| 3 | Uvicorn | BSD-3-Clause | yes |
| 3 | A QR code library (`segno` or `qrcode`) | BSD | yes |
| 3 | Tailscale client, mkcert | BSD-3-Clause | yes, installed separately by the user |
| 4 | NNCF | Apache-2.0 | yes |
| 6 | SQLite | public domain | yes |
| 6 | SQLCipher | BSD-3-Clause ([text](licenses/sqlcipher-BSD-3-Clause.txt)) | yes, its notice must be shown with any binary |
| 6 | `sqlcipher3` Python package | Zlib (the older `sqlcipher3-binary` says MIT) | yes |
| 6 | keyring | MIT | yes |
| 7 | Own "hey Lumen" wake word | your choice, but the training data's terms carry over | check every dataset used |
| any | Another Piper voice | varies by voice, and some allow no commercial use (`en_GB-alan` is one) | read its `MODEL_CARD` first |
| 8 | Grounding DINO, SAM 2 | Apache-2.0 | yes, used offline for labelling |
| 8 | PyTorch, torchvision, transformers, rfdetr (export and training only) | BSD-style, Apache-2.0 | yes |
| 8 | Ultralytics YOLO | AGPL-3.0 | not used. Adding it would put AGPL duties on the combined program. |
| evaluation | jiwer | Apache-2.0 | yes |
| evaluation | ORBIT and VizWiz datasets | see each dataset's page | read the terms before downloading |
| 9 | Cloud speech or chat APIs | the provider's terms of service | not a code license, but read what they do with the data |

## Before you share a bundle

Sharing this repository needs nothing beyond the files already here. Shipping an installer, a zip with the packages inside, or the model files needs more:

1. Run `uv run --no-dev python scripts/collect_licenses.py licenses-bundle` and include that folder. It copies each package's own license file and lists any that are missing.
2. Include `LICENSE`, this file and `licenses/`.
3. Offer the complete source code, including the source of the GPL and LGPL parts, for the exact versions shipped.
4. Remove the two non-commercial parts, or replace them.
5. Keep Apache-2.0 notices, and say so if you changed any of those files.

When you add a dependency or a model, add a row here in the same commit.
