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


def test_sentences_play_whole_through_one_open_speaker(monkeypatch):
    """Reopening the speaker for each sentence cut about 0.3 s off the end of the one before."""
    import numpy as np
    import sounddevice as sd

    streams = []

    class FakeStream:
        latency = 0.0

        def __init__(self, callback, **kw):
            self.callback, self.heard = callback, []
            streams.append(self)

        def start(self):
            pass

        def close(self):
            pass

        def pump(self, n=512):
            out = np.ones((n, 1), np.int16)
            self.callback(out, n, None, None)
            self.heard.append(out[:, 0].copy())

    monkeypatch.setattr(sd, "OutputStream", FakeStream)
    one, two = np.arange(1, 1301, dtype=np.int16), np.arange(2001, 2701, dtype=np.int16)

    async def go():
        audio = LaptopAudio()

        async def speaker():
            while True:
                if streams:
                    streams[0].pump()
                await asyncio.sleep(0)

        task = asyncio.create_task(speaker())
        await audio.play(one, 22050)
        await audio.play(two, 22050)
        heard = np.concatenate(streams[0].heard)
        assert heard[heard != 0].tolist() == [*one, *two]

        task.cancel()
        cut = asyncio.create_task(audio.play(np.ones(9000, np.int16), 22050))
        await asyncio.sleep(0)
        audio.stop_playback()
        await asyncio.wait_for(cut, 1)
        streams[0].heard.clear()
        streams[0].pump()
        assert not streams[0].heard[0].any()

    asyncio.run(go())
    assert len(streams) == 1


@pytest.mark.parametrize("plugged,on", [(False, True), (True, False), (None, False)])
def test_battery_mode_only_when_unplugged(monkeypatch, plugged, on):
    from types import SimpleNamespace

    import psutil

    from lumen.devices import keep_loaded, on_battery

    monkeypatch.setattr(psutil, "sensors_battery", lambda: SimpleNamespace(power_plugged=plugged))
    assert on_battery() is on and keep_loaded(-1) == ("10m" if on else -1)
    monkeypatch.setattr(psutil, "sensors_battery", lambda: None)  # a desktop
    assert not on_battery()
