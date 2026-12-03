import asyncio

import pytest

from lumen.devices import DeviceError, LaptopAudio, put_drop_oldest


def test_put_drop_oldest_keeps_newest():
    q = asyncio.Queue(maxsize=2)
    for i in range(5):
        put_drop_oldest(q, i)
    assert [q.get_nowait(), q.get_nowait()] == [3, 4]


def test_missing_mic_gives_clear_error(monkeypatch):
    import sounddevice as sd

    def broken(*a, **k):
        raise sd.PortAudioError("Invalid sample rate")

    monkeypatch.setattr(sd, "InputStream", broken)

    async def go():
        async for _ in LaptopAudio().frames():
            break

    with pytest.raises(DeviceError, match="16000 Hz"):
        asyncio.run(go())
