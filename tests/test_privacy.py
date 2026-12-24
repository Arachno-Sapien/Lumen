"""Nothing may leave the computer unless the user set up an online model (docs/05)."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Runs in its own process, so every library loads from scratch while Python reports each connection it opens.
LOAD_EVERYTHING = """
import sys
outside = []
def watch(event, args):
    if event == "socket.getaddrinfo":
        host = args[0]
    elif event == "socket.connect" and isinstance(args[1], tuple):
        host = args[1][0]
    else:
        return
    host = host.decode() if isinstance(host, bytes) else host
    if host not in (None, "", "localhost", "127.0.0.1", "::1"):
        outside.append(host)
sys.addaudithook(watch)

import asyncio, time
import numpy as np
import lumen.__main__ as app
from lumen import server, voices, bench
from lumen.audio import Vad, WakeWord, default_wakeword_path, make_stt, vad_model_path
from lumen.config import Config, profile
from lumen.find import Detector, Embedder
from lumen.speech import piper_voice

quiet = np.zeros(16000, np.float32)
Vad(vad_model_path(), threads=1).prob(np.zeros(512, np.int16))
WakeWord(default_wakeword_path()).hit(np.zeros(512, np.int16))
make_stt("en", app.MODELS, profile(Config())).transcribe(quiet)
piper_voice(app.MODELS, "en_US-lessac-medium")[0]("Hello.")
img = np.full((480, 640, 3), 128, np.uint8)
asyncio.run(Detector(app.MODELS).boxes(img))
asyncio.run(Embedder(app.MODELS).vectors([img]))
time.sleep(3)
print("OUTSIDE", sorted(set(outside)))
"""


def test_usage_reports_are_off_before_any_library_loads():
    code = "import lumen, os; print(os.environ['OPENVINO_TELEMETRY_OPTOUT'], os.environ['ORT_DISABLE_TELEMETRY'])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT).stdout.split() == ["1", "1"]


def test_openvino_reporting_is_not_installed():
    assert importlib.util.find_spec("openvino_telemetry") is None, "run: uv sync"


@pytest.mark.slow
def test_loading_every_model_contacts_nobody():
    done = subprocess.run([sys.executable, "-c", LOAD_EVERYTHING], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert "OUTSIDE []" in done.stdout, done.stdout[-500:] + done.stderr[-1500:]
