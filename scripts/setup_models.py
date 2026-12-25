"""Set Lumen up: download and check every model, prepare Ollama, then help with the phone and the voice.

The only place Lumen touches the internet (AGENTS.md). Safe to run again: it skips what is already there.
    uv run python scripts/setup_models.py
A hash of None means "not pinned yet": the script prints the hash so it can be pasted in.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx

from lumen.config import load, profile, version_at_least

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
VISION = ["rfdetr-nano/rfdetr-nano.onnx", "dinov2-small.onnx"]
# docs/03 explains each one. They keep the model small enough for a 4 GB graphics card, and loaded between questions.
OLLAMA_SETTINGS = {
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_CONTEXT_LENGTH": "4096",
    "OLLAMA_MAX_LOADED_MODELS": "1",
    "OLLAMA_NUM_PARALLEL": "1",
    "OLLAMA_KEEP_ALIVE": "-1",
}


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


def ensure_brain(client: httpx.Client, model: str) -> int:
    """Have Ollama download the model that answers questions, about 2 GB."""
    try:
        if any(m["name"] == model for m in client.get("/api/tags").raise_for_status().json()["models"]):
            print(f"{model} ok")
            return 0
        print(f"downloading {model}")
        with client.stream("POST", "/api/pull", json={"model": model}, timeout=600) as r:
            r.raise_for_status()
            shown = ""
            for line in r.iter_lines():
                step = json.loads(line)
                if "error" in step:
                    print(f"Ollama could not download {model}: {step['error']}")
                    return 1
                done = 100 * step.get("completed", 0) // step["total"] if step.get("total") else 0
                text = f"  {step.get('status', '')} {done // 10 * 10}%" if step.get("total") else f"  {step.get('status', '')}"
                if text != shown:
                    print(text)
                    shown = text
        return 0
    except httpx.HTTPError as e:
        print(f"Ollama could not download {model}: {e}")
        return 1


def ensure_vision() -> int:
    """Convert the two vision models. It needs PyTorch, which goes in a temporary environment, not in Lumen's own."""
    if all((MODELS / f).exists() for f in VISION):
        print("vision models ok")
        return 0
    print("preparing the vision models (several minutes the first time)")
    done = subprocess.run(["uv", "run", "--isolated", "--group", "export", "python", str(ROOT / "scripts" / "export_vision.py")], cwd=ROOT)
    return 0 if done.returncode == 0 else 1


def missing_settings(have: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in OLLAMA_SETTINGS.items() if have.get(k) != v}


def ollama_settings(ask=input) -> None:
    """Offer to save Ollama's settings for this Windows user."""
    if sys.platform != "win32":
        return
    import winreg

    have = dict(os.environ)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
        for i in range(winreg.QueryInfoKey(key)[1]):
            name, value, _ = winreg.EnumValue(key, i)
            have[name.upper()] = str(value)
    todo = missing_settings(have)
    if not todo:
        print("Ollama settings ok")
        return
    print("\nRecommended Ollama settings that are not set (docs/03 explains them):")
    for name, value in todo.items():
        print(f"  {name}={value}" + (f"  (now {have[name]})" if name in have else ""))
    print("They apply to everything you use Ollama for, not only Lumen.")
    try:
        yes = ask("Save them for your Windows user? [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        yes = False
    if yes:
        for name, value in todo.items():
            subprocess.run(["setx", name, value], check=True, stdout=subprocess.DEVNULL)
        print("Saved. Quit Ollama from the tray icon and start it again to use them.")
    else:
        print("Left as they are.")


def phone_status() -> None:
    from lumen.server import PORT, tailscale_url

    url = tailscale_url()
    if url:
        print(f"\nPhone page ready at {url}. Pair a phone with: uv run python -m lumen --phone --pair")
    else:
        print("\nTo use a phone as well (optional): install Tailscale on both, sign in to the same account, then run")
        print(f"  tailscale serve --bg {PORT}")


def make_icon(folder: Path | None = None) -> bool:
    """Put a Lumen icon on the desktop. It starts Lumen in a window, without a terminal."""
    if sys.platform != "win32":
        return False
    script = (
        "$s = New-Object -ComObject WScript.Shell; $d = if ($env:LUMEN_AT) { $env:LUMEN_AT } else { $s.SpecialFolders('Desktop') }; "
        "$l = $s.CreateShortcut((Join-Path $d 'Lumen.lnk')); $l.TargetPath = $env:LUMEN_EXE; $l.Arguments = '-m lumen --app'; "
        "$l.WorkingDirectory = $env:LUMEN_ROOT; $l.IconLocation = $env:LUMEN_ICO; $l.Description = 'Private voice and vision assistant'; $l.Save()"
    )
    env = {**os.environ, "LUMEN_ROOT": str(ROOT), "LUMEN_EXE": str(ROOT / ".venv" / "Scripts" / "pythonw.exe"),
           "LUMEN_ICO": str(ROOT / "dashboard" / "lumen.ico"), "LUMEN_AT": str(folder or "")}
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env).returncode == 0


def main() -> int:
    if check_ollama_version() != 0:
        return 1

    MODELS.mkdir(parents=True, exist_ok=True)
    bad = ensure_vision()  # first, before anything here loads a library that it might replace
    with httpx.Client(base_url=OLLAMA, timeout=30) as client:
        bad += ensure_brain(client, profile(load(ROOT / "config.toml"))["brain"])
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

    if bad:
        print("\nSetup did not finish. Fix the problem above and run it again; it continues where it stopped.")
        return 1
    phone_status()
    if sys.stdin.isatty():  # unattended runs skip this, or read end-of-input and leave everything as it is
        from lumen.voices import choose

        ollama_settings()
        choose()
    if make_icon():
        print("\nReady. Double-click the Lumen icon on your desktop.")
    else:
        print("\nReady. Start Lumen with: uv run python -m lumen --app")
    return 0


if __name__ == "__main__":
    sys.exit(main())
