from pathlib import Path

import numpy as np
import pytest
from piper import PiperVoice
from scipy.signal import resample_poly

MODELS = Path(__file__).resolve().parent.parent / "data" / "models"


@pytest.fixture(scope="session")
def _piper():
    return PiperVoice.load(str(MODELS / "en_US-lessac-medium.onnx"))


@pytest.fixture
def speech_16k(_piper):
    def synth(text: str) -> np.ndarray:
        audio_i16 = np.concatenate([c.audio_int16_array for c in _piper.synthesize(text)])
        audio_f32 = audio_i16.astype(np.float32) / 32768.0
        return resample_poly(audio_f32, 320, 441).astype(np.float32)

    return synth
