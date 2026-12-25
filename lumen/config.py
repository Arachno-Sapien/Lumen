"""Configuration, hardware profiles, and version checks for Lumen."""

from dataclasses import dataclass, fields
from pathlib import Path
import re
import tomllib
from urllib.parse import urlparse

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

PROFILES: dict[str, dict] = {
    "laptop-4gb": {
        "brain": "qwen3-vl:2b-instruct-q4_K_M",
        "stt": "moonshine-base",
        "stt_fallback": "whisper-base",
        "tts": "en_US-lessac-medium",
        "threads": {"stt": 4, "tts": 3, "vad": 1, "wake": 1, "vision": 2},
        "keep_alive": -1,
    },
    "cpu": {
        "brain": "qwen3-vl:2b-instruct",
        "stt": "moonshine-base",
        "stt_fallback": "whisper-base",
        "tts": "en_US-lessac-medium",
        "threads": {"stt": 4, "tts": 3, "vad": 1, "wake": 1, "vision": 2},
        "keep_alive": "10m",
    },
}


@dataclass(frozen=True)
class Config:
    profile: str = "laptop-4gb"
    language: str = "en"
    wake_word: bool = True
    hey_lumen: bool = True  # also wake to "hey Lumen", which means transcribing nearby speech in memory
    end_silence_ms: int = 300
    voice_interrupt: bool = False
    voice: str = ""  # "" uses the profile's voice
    volume: int = 100  # percent of full loudness
    speed: int = 100  # percent of the voice's normal speaking speed
    direction_style: str = "clock"
    camera_fov: int = 70  # horizontal, in degrees
    camera_faces_user: bool = True
    phone_url: str = ""  # https address the phone opens, from `tailscale serve`
    provider: str = "ollama"
    api_base: str = ""
    api_model: str = ""
    api_key_env: str = "LUMEN_API_KEY"
    cloud_images: bool = False
    cloud_memory: bool = False


def version_at_least(version: str, floor: tuple[int, int]) -> bool:
    """Return True if the major.minor of a dotted version string is >= floor."""
    parts = version.strip().lstrip("v").split(".")
    nums = [int(p.split("-")[0].split("+")[0]) for p in parts[:2]]
    while len(nums) < 2:
        nums.append(0)
    return (nums[0], nums[1]) >= floor


def load(path: Path) -> Config:
    """Load config.toml into a validated Config, falling back to defaults if absent."""
    if not path.exists():
        return Config()

    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    valid_keys = {f.name for f in fields(Config)}
    for key in raw:
        if key not in valid_keys:
            # Never include the value in errors in case a secret like api_key was provided.
            raise ValueError(f"Unknown config key: {key}")

    # Turning the wake word off has always meant button only, so "hey Lumen" is off too unless it was asked for by name.
    cfg = Config(**{"hey_lumen": raw.get("wake_word", True), **raw})
    if cfg.provider not in ("ollama", "openai"):
        raise ValueError(f"Unsupported provider: {cfg.provider}")

    if cfg.phone_url and not cfg.phone_url.startswith("https://"):
        raise ValueError("phone_url must start with https:// or phones will block the microphone and camera")

    if cfg.provider == "openai":
        if not cfg.api_base or not cfg.api_model:
            raise ValueError("provider='openai' requires non-empty api_base and api_model")
        parsed = urlparse(cfg.api_base)
        host = parsed.hostname or ""
        if parsed.scheme != "https" and not (parsed.scheme == "http" and host in _LOCAL_HOSTS):
            raise ValueError("api_base must use https:// unless targeting localhost")

    return cfg


def save(path: Path, key: str, value: str | int | bool) -> None:
    """Set one setting in config.toml and leave every other line alone."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    shown = f'"{value}"' if isinstance(value, str) else str(value).lower()
    for lead in ("", r"#[ \t]*"):  # the setting itself first, then its commented-out example
        rx = rf"(?m)^{lead}{key}[ \t]*=[ \t]*(?:\"[^\"\n]*\"|[^\s#]+)"
        text, found = re.subn(rx, lambda _: f"{key} = {shown}", text, count=1)
        if found:
            break
    path.write_text(text if found else f"{key} = {shown}\n{text}", encoding="utf-8", newline="\n")


def profile(cfg: Config) -> dict:
    """Return the hardware profile dictionary for cfg.profile."""
    if cfg.profile not in PROFILES:
        raise ValueError(f"Unknown profile: {cfg.profile}")
    return PROFILES[cfg.profile]
