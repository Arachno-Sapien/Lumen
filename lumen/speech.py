"""Piper TTS wrapper and pipelined sentence playback with barge-in stop."""

import asyncio
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

import numpy as np


def piper_voice(path: Path, threads: int = 3) -> tuple[Callable[[str], np.ndarray], int]:
    """Load a Piper voice with an explicit ORT thread budget and return (synth, sample_rate)."""
    import onnxruntime as ort
    from piper import PiperVoice

    voice = PiperVoice.load(str(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    voice.session = ort.InferenceSession(
        voice.session._model_path, opts, providers=["CPUExecutionProvider"]
    )

    def synth(text: str) -> np.ndarray:
        chunks = [c.audio_int16_array for c in voice.synthesize(text)]
        if not chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(chunks)

    return synth, voice.config.sample_rate


class Mouth:
    """Overlaps synthesis of sentence N+1 with playback of sentence N."""

    def __init__(
        self,
        synth: Callable[[str], np.ndarray],
        play: Callable[[np.ndarray], Awaitable[None]],
        max_queue: int = 4,
    ) -> None:
        self._synth = synth
        self._play = play
        self._max_queue = max_queue
        self._queue: asyncio.Queue[np.ndarray | None] | None = None
        self._prod: asyncio.Task[None] | None = None
        self._cons: asyncio.Task[None] | None = None
        self._speaking = False
        self._stopped = False

    @property
    def speaking(self) -> bool:
        return self._speaking

    def _clear_queue(self) -> None:
        if self._queue is None:
            return
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def stop(self) -> None:
        self._stopped = True
        self._speaking = False
        for t in (self._prod, self._cons):
            if t is not None and not t.done():
                t.cancel()
        self._clear_queue()

    async def speak(self, sentences: AsyncIterator[str]) -> None:
        q: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=self._max_queue)
        self._queue = q
        self._stopped = False
        self._speaking = True

        async def producer() -> None:
            try:
                async for sentence in sentences:
                    if not sentence or self._stopped:
                        continue
                    audio = await asyncio.to_thread(self._synth, sentence)
                    if self._stopped:
                        break
                    await q.put(audio)
            finally:
                if not self._stopped:
                    await q.put(None)

        async def consumer() -> None:
            while True:
                item = await q.get()
                if item is None or self._stopped:
                    break
                await self._play(item)

        self._prod = asyncio.create_task(producer())
        self._cons = asyncio.create_task(consumer())
        try:
            await asyncio.gather(self._prod, self._cons)
        except asyncio.CancelledError:
            if not self._stopped:
                for t in (self._prod, self._cons):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(self._prod, self._cons, return_exceptions=True)
                raise
            await asyncio.gather(self._prod, self._cons, return_exceptions=True)
        finally:
            self._clear_queue()
            self._prod = None
            self._cons = None
            self._queue = None
            self._speaking = False
