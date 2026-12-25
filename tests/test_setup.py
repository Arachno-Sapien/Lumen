import json
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import setup_models as setup


def ollama(tags, pull=()):
    def answer(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": t} for t in tags]})
        asked.append(json.loads(request.content)["model"])
        return httpx.Response(200, text="\n".join(json.dumps(p) for p in pull))

    asked = []
    return httpx.Client(base_url="http://x", transport=httpx.MockTransport(answer)), asked


def test_the_model_is_downloaded_only_when_missing():
    client, asked = ollama(["m:1"])
    assert setup.ensure_brain(client, "m:1") == 0 and asked == []
    client, asked = ollama([], [{"status": "pulling", "total": 10, "completed": 5}, {"status": "success"}])
    assert setup.ensure_brain(client, "m:1") == 0 and asked == ["m:1"]


def test_a_failed_download_stops_setup():
    client, _ = ollama([], [{"error": "no space left"}])
    assert setup.ensure_brain(client, "m:1") == 1


def test_only_missing_or_different_settings_are_offered():
    good = dict(setup.OLLAMA_SETTINGS)
    assert setup.missing_settings(good) == {}
    assert setup.missing_settings({**good, "OLLAMA_KEEP_ALIVE": "5m"}) == {"OLLAMA_KEEP_ALIVE": "-1"}


def test_settings_change_only_after_a_yes(monkeypatch):
    ran = []
    monkeypatch.setattr(setup, "missing_settings", lambda have: {"OLLAMA_KEEP_ALIVE": "-1"})
    monkeypatch.setattr(setup.subprocess, "run", lambda cmd, **_: ran.append(cmd))
    monkeypatch.setattr(setup.sys, "platform", "win32")
    for answer in ("", "n", "what"):
        setup.ollama_settings(ask=lambda _: answer)
    assert ran == []
    setup.ollama_settings(ask=lambda _: "y")
    assert ran == [["setx", "OLLAMA_KEEP_ALIVE", "-1"]]


def test_the_icon_starts_lumen_without_a_terminal(tmp_path):
    import subprocess

    import pytest

    if sys.platform != "win32":
        pytest.skip("Windows only")
    assert setup.make_icon(tmp_path) and (tmp_path / "Lumen.lnk").exists()
    ask = f"$l = (New-Object -ComObject WScript.Shell).CreateShortcut('{tmp_path / 'Lumen.lnk'}'); $l.TargetPath; $l.Arguments; $l.WorkingDirectory"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, text=True).stdout.splitlines()
    assert out[0].endswith("pythonw.exe") and Path(out[0]).exists() and out[1] == "-m lumen --app" and Path(out[2]) == setup.ROOT
