"""Laptop microphone, speaker, bounded queue helper, and push-to-talk key check."""

import asyncio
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


class LaptopAudio:
    """16 kHz mono Int16 mic input and non-blocking speaker output via sounddevice."""

    def __init__(self, block: int = 512, rate: int = 16000) -> None:
        self.block = block
        self.rate = rate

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

    async def play(self, audio: np.ndarray, rate: int) -> None:
        import sounddevice as sd

        if len(audio) == 0:
            return
        try:
            sd.play(audio, samplerate=rate, blocking=False)
            while True:
                stream = sd.get_stream()
                if stream is None or not stream.active:
                    break
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            sd.stop()
            raise
        except sd.PortAudioError as e:
            raise DeviceError(f"Speaker playback failed at {rate} Hz: {e}.") from e

    def stop_playback(self) -> None:
        import sounddevice as sd

        sd.stop()
