import asyncio
import json
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from lumen import server
from lumen.devices import DeviceError

ORIGIN = {"origin": "http://localhost:8765"}


class Devices:
    """The part of Memory that pairing uses. The test client runs the server in another thread."""

    def __init__(self):
        self.hashes = []

    def add_device(self, h):
        self.hashes.append(h)

    def devices(self):
        return self.hashes

    def forget_devices(self):
        self.hashes = []


@pytest.fixture
def setup():
    memory = Devices()
    phone, pairing = server.Phone(), server.Pairing(memory)
    client = TestClient(server.build(phone, pairing, server.origins_for(""), hello_seconds=1.0))
    yield client, phone, pairing, memory


def hello(client, headers=ORIGIN, **fields):
    ws = client.websocket_connect("/ws", headers=headers)
    ws.__enter__()
    ws.send_text(json.dumps({"type": "hello", **fields}))
    return ws


def refused(make):
    with pytest.raises(WebSocketDisconnect) as e:
        make().receive_text()
    return e.value.code


def test_a_token_pairs_one_phone_once_and_its_key_works_later(setup):
    client, _, pairing, memory = setup
    token = pairing.new_token()
    ws = hello(client, token=token)
    key = json.loads(ws.receive_text())["device_key"]
    ws.close()
    assert refused(lambda: hello(client, token=token)) == 4001
    again = hello(client, device_key=key)
    assert json.loads(again.receive_text()) == {"type": "ready"}
    again.close()
    assert key not in memory.devices()[0] and len(memory.devices()[0]) == 64  # only a hash is kept
    memory.forget_devices()
    assert refused(lambda: hello(client, device_key=key)) == 4001


@pytest.mark.parametrize("fields", [{}, {"token": ""}, {"token": "guess"}, {"device_key": "guess"}, {"device_key": None}, {"token": "é"}])
def test_strangers_are_refused(setup, fields):
    client, _, pairing, _ = setup
    pairing.new_token()
    assert refused(lambda: hello(client, **fields)) == 4001


def test_expired_token_is_refused(setup, monkeypatch):
    client, _, pairing, _ = setup
    token = pairing.new_token()
    real = time.monotonic
    monkeypatch.setattr(server.time, "monotonic", lambda: real() + server.TOKEN_SECONDS + 1)
    assert refused(lambda: hello(client, token=token)) == 4001


@pytest.mark.parametrize("headers", [{"origin": "https://evil.example"}, {}])
def test_other_websites_cannot_connect(setup, headers):
    client, _, pairing, _ = setup
    token = pairing.new_token()
    with pytest.raises(WebSocketDisconnect):
        hello(client, headers=headers, token=token).receive_text()


def test_silence_and_nonsense_instead_of_hello_are_cut_off(setup):
    client, *_ = setup
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers=ORIGIN) as ws:
            ws.receive_text()
    for junk in ("not json", "[]", "7"):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers=ORIGIN) as ws:
                ws.send_text(junk)
                ws.receive_text()


def test_page_is_served_with_strict_headers_and_no_extras(setup):
    client, *_ = setup
    r = client.get("/")
    assert r.status_code == 200 and "Lumen" in r.text and "default-src 'none'" in r.headers["content-security-policy"]
    for path in ("/docs", "/openapi.json", "/../config.toml", "/..%2fconfig.toml", "/%2e%2e/data/memory.db"):
        assert client.get(path).status_code == 404


class Socket:
    def __init__(self):
        self.sent = []

    async def send_text(self, t):
        self.sent.append(json.loads(t))

    async def send_bytes(self, b):
        self.sent.append(b)

    async def close(self, *_):
        self.sent.append("closed")


def test_phone_stands_in_for_mic_speaker_and_camera():
    async def go():
        phone, sock = server.Phone(), Socket()
        with pytest.raises(DeviceError, match="No phone"):
            await phone.frame()
        await phone.play(np.ones(100, np.int16), 22050)  # nobody listening: returns at once
        await phone.attach(sock)

        pcm = np.arange(512, dtype="<i2")
        phone.receive(b"\x01" + pcm.tobytes())
        phone.receive(b"\x01short")
        phone.receive(b"")
        assert (await anext(phone.frames())).tolist() == pcm.tolist() and phone._mic.empty()

        img = np.full((48, 64, 3), 200, np.uint8)
        for body, ok in ((cv2.imencode(".jpg", img)[1].tobytes(), True), (b"not a jpeg", False), (b"", False)):
            task = asyncio.create_task(phone.frame())
            await asyncio.sleep(0)
            phone.receive(b"\x02" + body)
            if ok:
                assert (await task).shape == (48, 64, 3)
            else:
                with pytest.raises(DeviceError):
                    await task

        task = asyncio.create_task(phone.play(np.ones(22050 * 5, np.int16), 22050))
        await asyncio.sleep(0.05)
        phone.stop_playback()
        await asyncio.wait_for(task, 1)
        await asyncio.sleep(0)
        assert {"type": "stop_audio"} in sock.sent

        phone.control({"type": "ptt"})
        assert phone.pressed() and not phone.pressed()

        task = asyncio.create_task(phone.frame())
        await asyncio.sleep(0)
        phone.detach(sock)
        with pytest.raises(DeviceError, match="disconnected"):
            await task

    asyncio.run(go())


def test_a_second_phone_replaces_the_first():
    async def go():
        phone, a, b = server.Phone(), Socket(), Socket()
        await phone.attach(a)
        await phone.attach(b)
        phone.detach(a)  # the old one leaving must not disconnect the new one
        assert "closed" in a.sent and await phone._send({"type": "x"})

    asyncio.run(go())
