"""Hear Lumen's voices and pick one: uv run python -m lumen.voices"""

import asyncio
from pathlib import Path
import re
from typing import Callable

from lumen.config import load, profile

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.toml"
MODELS = ROOT / "data" / "models"

VOICES = [
    ("British man, deepest", "en_GB-vctk-medium:p254"),
    ("British man, deep and slower", "en_GB-vctk-medium:p256"),
    ("British man, even", "en_GB-vctk-medium:p270"),
    ("British man, neutral", "en_GB-vctk-medium:p226"),
    ("Northern English man", "en_GB-northern_english_male-medium"),
    ("American woman (not for commercial use)", "en_US-lessac-medium"),
]


def save_voice(path: Path, voice: str) -> None:
    """Set voice in config.toml and leave every other line alone."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    line = f'voice = "{voice}"  # change with: uv run python -m lumen.voices'
    text, found = re.subn(r"(?m)^#?[ \t]*voice[ \t]*=.*$", lambda _: line, text, count=1)
    path.write_text(text if found else f"{line}\n{text}", encoding="utf-8", newline="\n")


def _say(voice: str) -> None:
    from lumen.devices import LaptopAudio
    from lumen.speech import piper_voice

    synth, rate = piper_voice(MODELS, voice)
    audio = LaptopAudio()
    try:
        asyncio.run(audio.play(synth("Hello, I'm Lumen. This is how I sound. Press Enter to keep this voice."), rate))
    finally:
        audio.close()


def choose(path: Path = CONFIG, ask: Callable[[str], str] = input, say: Callable[[str], None] = _say) -> None:
    """Play voices by number until the user keeps one or leaves."""
    cfg = load(path)
    current = cfg.voice or profile(cfg)["tts"]
    print("\nLumen's voice:")
    for i, (label, voice) in enumerate(VOICES, 1):
        print(f"  {i}. {label}{'  <- current' if voice == current else ''}")

    heard = None
    while True:
        prompt = "Enter to keep this voice, another number to compare, or q to leave: " if heard else (
            "Type a number to hear a voice, or press Enter to leave it as it is: ")
        try:
            answer = ask(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "q"
        if answer == "q" or (not answer and heard is None):
            print("\nVoice not changed.")
            return
        if not answer:
            save_voice(path, heard)
            print("Saved. Lumen will use it the next time it starts.")
            return
        if answer.isdecimal() and 1 <= int(answer) <= len(VOICES):
            heard = VOICES[int(answer) - 1][1]
            say(heard)
        else:
            print(f"Please type a number from 1 to {len(VOICES)}.")


if __name__ == "__main__":
    choose()
