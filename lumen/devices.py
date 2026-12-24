"""Laptop microphone, speaker, webcam, bounded queue helper, and push-to-talk key check."""

import asyncio
import threading
from typing import AsyncIterator

import numpy as np


class DeviceError(RuntimeError):
    """Raised when an audio input or output device cannot be opened."""


def put_drop_oldest(q: asyncio.Queue, item) -> None:
    """Insert item into a bounded queue, dropping the oldest entry if full."""
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(item)


def enter_pressed() -> bool:
    """Return True if Enter was pressed in the Windows console without blocking."""
    try:
        import msvcrt
    except ImportError:
        return False
    pressed = False
    while msvcrt.kbhit():
        if msvcrt.getwch() in ("\r", "\n"):
            pressed = True
    return pressed


def on_battery() -> bool:
    """True when the laptop is unplugged. A computer without a battery is never on battery."""
    import psutil

    battery = psutil.sensors_battery()
    return battery is not None and battery.power_plugged is False


def keep_loaded(normal: int | str) -> int | str:
    """How long Ollama should keep the model after a request: less on battery, so the GPU can sleep."""
    return "10m" if on_battery() else normal


class LaptopAudio:
    """16 kHz mono Int16 mic input and non-blocking speaker output via sounddevice."""

    def __init__(self, block: int = 512, rate: int = 16000) -> None:
        self.block = block
        self.rate = rate
        self._out = None
        self._out_rate: int | None = None
        self._pending = np.zeros(0, dtype=np.int16)
        self._lock = threading.Lock()

    async def frames(self) -> AsyncIterator[np.ndarray]:
        import sounddevice as sd

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=62)

        def callback(indata, frames_count, time_info, status) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(put_drop_oldest, q, indata[:, 0].copy())

        try:
            stream = sd.InputStream(
                samplerate=self.rate,
                channels=1,
                dtype="int16",
                blocksize=self.block,
                callback=callback,
            )
        except sd.PortAudioError as e:
            raise DeviceError(
                f"Microphone could not open at {self.rate} Hz mono: {e}. "
                "Check Windows Settings > System > Sound > Input."
            ) from e

        try:
            with stream:
                while True:
                    yield await q.get()
        except sd.PortAudioError as e:
            raise DeviceError(
                f"Microphone could not open at {self.rate} Hz mono: {e}. "
                "Check Windows Settings > System > Sound > Input."
            ) from e

    @property
    def latency(self) -> float:
        """Seconds between handing audio to the speaker stream and hearing it, as the driver reports it."""
        return self._out.latency if self._out is not None else 0.0

    def _fill(self, out, n: int, _time, _status) -> None:
        with self._lock:
            chunk, self._pending = self._pending[:n], self._pending[n:]
        out[: len(chunk), 0] = chunk
        out[len(chunk) :] = 0

    async def play(self, audio: np.ndarray, rate: int) -> None:
        """Play audio through one speaker stream that stays open for the whole session.

        Opening a stream per sentence cut the end off the sentence before it.
        """
        import sounddevice as sd

        if len(audio) == 0:
            return
        try:
            if self._out_rate != rate:
                self.close()
                self._out = sd.OutputStream(samplerate=rate, channels=1, dtype="int16", callback=self._fill)
                self._out.start()
                self._out_rate = rate
            with self._lock:
                self._pending = np.concatenate([self._pending, audio])
            while len(self._pending):
                await asyncio.sleep(0.01)
            await asyncio.sleep(self._out.latency)
        except asyncio.CancelledError:
            self.stop_playback()
            raise
        except sd.PortAudioError as e:
            raise DeviceError(f"Speaker playback failed at {rate} Hz: {e}.") from e

    def stop_playback(self) -> None:
        with self._lock:
            self._pending = self._pending[:0]

    def close(self) -> None:
        if self._out is not None:
            self._out.close()
            self._out = self._out_rate = None


class Camera:
    """Webcam that opens on the first request and closes after idle_s, so its light means it's in use."""

    def __init__(self, index: int = 0, idle_s: float = 60.0) -> None:
        self._index = index
        self._idle_s = idle_s
        self._cap = None
        self._lock = threading.Lock()
        self._timer: asyncio.TimerHandle | None = None

    async def frame(self) -> np.ndarray:
        """Return one fresh BGR frame."""
        if self._timer is not None:
            self._timer.cancel()
        try:
            return await asyncio.to_thread(self._grab)
        finally:
            loop = asyncio.get_running_loop()
            self._timer = loop.call_later(self._idle_s, lambda: loop.run_in_executor(None, self.close))

    def _grab(self) -> np.ndarray:
        import cv2

        with self._lock:
            if self._cap is None:
                cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    raise DeviceError("The camera could not open. Check that no other app is using it.")
                self._cap = cap
                skip = 15  # auto-exposure needs about half a second of frames
            else:
                skip = 4  # drop frames buffered since the last request
            for _ in range(skip):
                self._cap.grab()
            ok, img = self._cap.read()
            if not ok:
                self._cap.release()
                self._cap = None
                raise DeviceError("The camera stopped sending pictures.")
            return img

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
