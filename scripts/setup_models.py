"""Download every runtime model into data/models and check SHA-256 hashes.

The only place Lumen touches the internet (AGENTS.md). Run once:
    uv run python scripts/setup_models.py
A hash of None means "not pinned yet": the script prints the hash so it can be pasted in.
"""
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx

from lumen.config import version_at_least

MODELS = ROOT / "data" / "models"
OLLAMA = "http://127.0.0.1:11434"
MIN_OLLAMA_VERSION = (0, 40)

FILES = {
    "kokoro-v1.0.int8.onnx": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
        "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    ),
    "voices-v1.0.bin": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    ),
    "en_US-lessac-medium.onnx": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx?download=true",
        "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
    ),
    "en_US-lessac-medium.onnx.json": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json?download=true",
        "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
    ),
    "en_GB-northern_english_male-medium.onnx": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx?download=true",
        "41199d55776c142c151e018cf77bea80ca5f01b7b834f81cd781df5b751bf2fb",
    ),
    "en_GB-northern_english_male-medium.onnx.json": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx.json?download=true",
        "0159d481609238e47e31114496d004b86d7b49d1f95a81adfb6e5ff758d99013",
    ),
    "en_GB-vctk-medium.onnx": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx?download=true",
        "fc3d92d266b1a6c03af2a38215e0eee430ca7fb360f641d7c3dcb17c7670c0f3",
    ),
    "en_GB-vctk-medium.onnx.json": (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx.json?download=true",
        "8cc5a7678bf893c35cb6fde5d0812fb7e2b63e1eef54db250afd525277471f2d",
    ),
    # Test fixture for the bench, not a runtime model (COCO val2017; the photo belongs to its Flickr author, so don't redistribute it).
    "coco-000000039769.jpg": (
        "http://images.cocodataset.org/val2017/000000039769.jpg",
        "dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e",
    ),
}

MOONSHINE_PINNED = {
    "moonshine-base/encoder_model.onnx": "153e128e7abd64a74ee47f2c3f585c3171c4d46cbb368b032827934c4e01e779",
    "moonshine-base/decoder_model_merged.onnx": "58778763ca8438963190244d6b26572bdca2cedec56a4b91e828f3f2d69ef3c5",
}

WHISPER = ["small", "base"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_pinned(rel_name: str, path: Path, pinned: str | None) -> int:
    digest = sha256(path)
    if pinned is None:
        print(f"UNPINNED {rel_name} sha256={digest}")
        return 0
    if digest != pinned:
        print(f"HASH MISMATCH {rel_name}: got {digest}")
        path.unlink()
        return 1
    return 0


def ensure_moonshine_base() -> int:
    dest_dir = MODELS / "moonshine-base"
    dest_dir.mkdir(parents=True, exist_ok=True)
    enc_dest = dest_dir / "encoder_model.onnx"
    dec_dest = dest_dir / "decoder_model_merged.onnx"
    if not enc_dest.exists() or not dec_dest.exists():
        import moonshine_onnx

        m = moonshine_onnx.MoonshineOnnxModel(model_name="moonshine/base")
        shutil.copy2(m.encoder._model_path, enc_dest)
        shutil.copy2(m.decoder._model_path, dec_dest)
    bad = 0
    for rel_name, pinned in MOONSHINE_PINNED.items():
        bad += check_pinned(rel_name, MODELS / rel_name, pinned)
    return bad


def check_ollama_version() -> int:
    try:
        r = httpx.get(f"{OLLAMA}/api/version", timeout=5.0)
        r.raise_for_status()
        ver = r.json().get("version", "")
    except Exception as e:
        print(f"Ollama >= 0.40 required, could not reach {OLLAMA}: {e}")
        return 1
    if not version_at_least(ver, MIN_OLLAMA_VERSION):
        print(f"Ollama >= 0.40 required, found {ver}. Update from the tray icon.")
        return 1
    print(f"ollama {ver} ok")
    return 0


def main() -> int:
    if check_ollama_version() != 0:
        return 1

    MODELS.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, (url, pinned) in FILES.items():
        path = MODELS / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, path)
        bad += check_pinned(name, path, pinned)

    bad += ensure_moonshine_base()

    from faster_whisper import download_model

    for size in WHISPER:
        print(f"whisper {size} -> {download_model(size, output_dir=str(MODELS / f'whisper-{size}'))}")

    import openwakeword.utils

    if hasattr(openwakeword.utils, "download_models"):
        openwakeword.utils.download_models()

    if not bad and sys.stdin.isatty():  # unattended runs skip this, or read end-of-input and leave the voice as it is
        from lumen.voices import choose

        choose()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
