"""Voice activity detection, endpointing, wake word, and speech-to-text."""

from collections import deque
import math
from pathlib import Path
from typing import AsyncIterator, Callable

import numpy as np


def ort_options(threads: int):
    import onnxruntime as ort

    ort.disable_telemetry_events()  # Windows may otherwise collect them for Microsoft
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return opts


def vad_model_path() -> Path:
    """Return the path to Silero VAD v6 bundled with faster-whisper."""
    import faster_whisper

    return Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"


def default_wakeword_path() -> Path:
    """Return the bundled openWakeWord stand-in model path."""
    import openwakeword

    return Path(openwakeword.__file__).parent / "resources" / "models" / "hey_jarvis_v0.1.onnx"


class Endpointer:
    """Frame-counter VAD endpointer producing 'start' and 'end' events."""

    def __init__(
        self,
        threshold: float = 0.5,
        end_silence_ms: int = 300,
        min_speech_ms: int = 160,
        frame_ms: int = 32,
        max_utterance_ms: int = 15000,
    ) -> None:
        self.threshold = threshold
        self.min_speech_frames = max(1, math.ceil(min_speech_ms / frame_ms))
        self._frame_ms = frame_ms
        self.set_silence(end_silence_ms)
        self.max_utterance_frames = max(1, math.ceil(max_utterance_ms / frame_ms))
        self.reset()

    def set_silence(self, ms: int) -> None:
        """How long a pause ends what the user is saying."""
        self.end_silence_frames = max(1, math.ceil(ms / self._frame_ms))
        self.end_silence_s = self.end_silence_frames * self._frame_ms / 1000

    def reset(self) -> None:
        self._started = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._total_frames = 0

    def feed(self, prob: float) -> str | None:
        is_speech = prob >= self.threshold

        if not self._started:
            if is_speech:
                self._speech_frames += 1
                if self._speech_frames >= self.min_speech_frames:
                    self._started = True
                    self._total_frames = self._speech_frames
                    self._silence_frames = 0
                    return "start"
            else:
                self._speech_frames = 0
            return None

        self._total_frames += 1
        if is_speech:
            self._silence_frames = 0
        else:
            self._silence_frames += 1
            if self._silence_frames >= self.end_silence_frames:
                self.reset()
                return "end"

        if self._total_frames >= self.max_utterance_frames:
            self.reset()
            return "end"

        return None


class Vad:
    """Silero VAD v6 ONNX wrapper for 512-sample (32 ms) 16 kHz frames."""

    def __init__(self, model_path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        self._sess = ort.InferenceSession(
            str(model_path),
            ort_options(threads),
            providers=["CPUExecutionProvider"],
        )
        self.reset()

    def reset(self) -> None:
        self._ctx = np.zeros(64, dtype=np.float32)
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        arr = np.asarray(frame)
        if arr.ndim != 1 or arr.shape[0] != 512:
            raise ValueError(f"VAD frame must have 512 samples, got shape {arr.shape}")
        if np.issubdtype(arr.dtype, np.integer):
            x = arr.astype(np.float32) / 32768.0
        else:
            x = arr.astype(np.float32, copy=False)

        inp = np.concatenate([self._ctx, x])[None, :]
        self._ctx = x[-64:].copy()
        out, self._h, self._c = self._sess.run(
            None, {"input": inp, "h": self._h, "c": self._c}
        )
        return float(np.asarray(out).item())


class Stt:
    """Moonshine base ONNX speech-to-text wrapper (16 kHz float32 audio)."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        import moonshine_onnx
        import onnxruntime as ort

        opts = ort_options(threads)
        model = moonshine_onnx.MoonshineOnnxModel(
            models_dir=str(model_dir), model_name="base"
        )
        model.encoder = ort.InferenceSession(
            model.encoder._model_path, opts, providers=["CPUExecutionProvider"]
        )
        model.decoder = ort.InferenceSession(
            model.decoder._model_path, opts, providers=["CPUExecutionProvider"]
        )
        self._model = model
        self._tokenizer = moonshine_onnx.load_tokenizer()

    def transcribe(self, audio: np.ndarray) -> str:
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        tokens = self._model.generate(x)
        return self._tokenizer.decode_batch(tokens)[0].strip()


class WhisperStt:
    """faster-whisper int8 STT fallback for non-English languages."""

    def __init__(self, model_dir: Path, language: str, threads: int = 4) -> None:
        from faster_whisper import WhisperModel

        self.language = language
        self._model = WhisperModel(
            str(model_dir),
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            num_workers=1,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        x = np.asarray(audio, dtype=np.float32).ravel()
        segs, _ = self._model.transcribe(
            x,
            language=self.language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text for s in segs).strip()


def make_stt(language: str, models: Path, prof: dict) -> Stt | WhisperStt:
    """Return Moonshine for English, or Whisper base int8 for other languages."""
    threads = prof["threads"]["stt"]
    if language == "en":
        return Stt(models / prof["stt"], threads=threads)
    return WhisperStt(models / prof["stt_fallback"], language, threads=threads)


class WakeWord:
    """openWakeWord wrapper buffering Int16 frames to 1,280 samples (80 ms)."""

    def __init__(self, model_path: Path) -> None:
        from openwakeword.model import Model

        self._model = Model(wakeword_model_paths=[str(model_path)])
        self._buf = np.zeros(0, dtype=np.int16)

    def hit(self, frame: np.ndarray) -> bool:
        arr = np.asarray(frame, dtype=np.int16).ravel()
        self._buf = np.concatenate([self._buf, arr])
        detected = False
        while len(self._buf) >= 1280:
            chunk = self._buf[:1280]
            self._buf = self._buf[1280:]
            scores = self._model.predict(chunk)
            if max(scores.values(), default=0.0) > 0.5:
                detected = True
        return detected


class Ears:
    """Pre-roll buffer, VAD utterance segmentation, and sustained-speech barge-in."""

    # Frames of 32 ms to keep from before the wake word was noticed. Less cuts "what's" off a question said in the same
    # breath, more lets the end of "Jarvis" in (docs/09, Finding 6).
    AFTER_WAKE = 4

    def __init__(
        self,
        prob: Callable[[np.ndarray], float],
        endpointer: Endpointer,
        # 480 ms. Moonshine returns an empty transcript when speech follows more than
        # about 0.7 s of quiet, so a longer pre-roll loses commands.
        preroll_frames: int = 15,
        on_frame: Callable[[np.ndarray, float], None] | None = None,
        on_start: Callable[[], None] | None = None,
    ) -> None:
        self._prob = prob
        self._endpointer = endpointer
        self._preroll_frames = preroll_frames
        self._on_frame = on_frame
        self._on_start = on_start
        self.last_prob: float = 0.0
        self._barge_streak: int = 0
        self._drop: int | None = None

    def drop(self, keep: int = 0) -> None:
        """Forget audio heard so far (the wake phrase, or Lumen's own voice), except the last keep frames."""
        self._drop = keep

    def barge_in(self, speaking: bool) -> bool:
        if not speaking:
            self._barge_streak = 0
            return False
        if self.last_prob >= 0.8:
            self._barge_streak += 1
            if self._barge_streak >= 7:
                self._barge_streak = 0
                return True
        else:
            self._barge_streak = 0
        return False

    async def utterances(self, frames: AsyncIterator[np.ndarray]) -> AsyncIterator[np.ndarray]:
        preroll: deque[np.ndarray] = deque(maxlen=self._preroll_frames)
        active: list[np.ndarray] = []
        capturing = False

        async for raw in frames:
            arr = np.asarray(raw)
            if np.issubdtype(arr.dtype, np.integer):
                f32 = arr.astype(np.float32) / 32768.0
            else:
                f32 = arr.astype(np.float32, copy=False)

            p = float(self._prob(raw))
            self.last_prob = p
            if self._on_frame is not None:
                self._on_frame(arr, p)
            if self._drop is not None:
                heard = active or list(preroll)
                tail = heard[len(heard) - min(self._drop, len(heard)) :]  # the command may already have begun
                self._drop, capturing = None, False
                preroll.clear()
                preroll.extend([*tail, f32])
                active.clear()
                self._endpointer.reset()
                continue

            ev = self._endpointer.feed(p)
            if not capturing:
                if ev == "start":
                    capturing = True
                    if self._on_start is not None:
                        self._on_start()
                    active = list(preroll)
                    active.append(f32)
                    preroll.clear()
                else:
                    preroll.append(f32)
            else:
                active.append(f32)
                if ev == "end":
                    capturing = False
                    utterance = np.concatenate(active)
                    active.clear()
                    yield utterance
