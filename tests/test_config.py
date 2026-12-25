from pathlib import Path

import pytest

from lumen.config import Config, load, profile, version_at_least


def test_version_at_least():
    assert version_at_least("0.40.19", (0, 40))
    assert version_at_least("1.2.0", (0, 40))
    assert not version_at_least("0.19.0", (0, 40))
    assert not version_at_least("0.4.0", (0, 40))


def test_missing_file_gives_defaults(tmp_path: Path):
    assert load(tmp_path / "nope.toml") == Config()


def test_values_override(tmp_path: Path):
    p = tmp_path / "c.toml"
    p.write_text('language = "ur"\nend_silence_ms = 700\n', encoding="utf-8")
    cfg = load(p)
    assert cfg.language == "ur" and cfg.end_silence_ms == 700


def test_unknown_key_rejected(tmp_path: Path):
    p = tmp_path / "c.toml"
    p.write_text("wakeword = false\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wakeword"):
        load(p)


def test_profile_threads():
    assert profile(Config())["threads"] == {"stt": 4, "tts": 3, "vad": 1, "wake": 1, "vision": 2}


def test_unknown_profile_rejected():
    with pytest.raises(ValueError, match="gpu-99gb"):
        profile(Config(profile="gpu-99gb"))


def test_cloud_provider_needs_https(tmp_path: Path):
    p = tmp_path / "c.toml"
    p.write_text('provider = "openai"\napi_base = "http://api.example.com/v1"\napi_model = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="https"):
        load(p)


def test_local_openai_compatible_server_allowed(tmp_path: Path):
    p = tmp_path / "c.toml"
    p.write_text('provider = "openai"\napi_base = "http://127.0.0.1:1234/v1"\napi_model = "local"\n', encoding="utf-8")
    assert load(p).provider == "openai"


def test_api_key_cannot_live_in_config(tmp_path: Path):
    p = tmp_path / "c.toml"
    p.write_text('api_key = "sk-secret"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="api_key") as e:
        load(p)
    assert "sk-secret" not in str(e.value)


@pytest.mark.parametrize("text,jarvis,lumen", [
    ("", True, True), ("wake_word = false", False, False), ("wake_word = false\nhey_lumen = true", False, True), ("hey_lumen = false", True, False),
])
def test_button_only_listening_stays_button_only(tmp_path: Path, text, jarvis, lumen):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    assert (load(p).wake_word, load(p).hey_lumen) == (jarvis, lumen)
