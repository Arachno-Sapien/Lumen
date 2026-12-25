import asyncio
import json
import time

import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from lumen import server
from lumen.devices import DeviceError

ORIGIN = {"origin": "http://localhost:8765"}


class Devices:
    """The part of Memory that pairing uses. The test client runs the server in another thread."""

    def __init__(self):
        self.hashes, self.era = [], 0

    def pairing_era(self):
        return self.era

    def add_device(self, h):
        self.hashes.append(h)

    def devices(self):
        return self.hashes

    def forget_devices(self):
        self.hashes, self.era = [], self.era + 1


@pytest.fixture
def setup():
    memory = Devices()
    phone, pairing = server.Phone(), server.Pairing(memory)
    client = TestClient(server.build(phone, pairing, server.origins_for(""), hello_seconds=1.0, recheck=0.05))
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


def test_unpairing_disconnects_a_live_phone_and_cancels_an_open_code(setup):
    client, phone, pairing, memory = setup
    ws = hello(client, token=pairing.new_token())
    ws.receive_text()
    unused = pairing.new_token()
    memory.forget_devices()
    with pytest.raises(WebSocketDisconnect) as e:
        ws.receive_text()
    assert e.value.code == 4001 and phone._ws is None
    assert refused(lambda: hello(client, token=unused)) == 4001


def test_picture_size_is_read_without_opening_it():
    small = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
    assert server.jpeg_size(small) == (64, 48)
    bomb = bytearray(small)
    i = bomb.index(b"\xff\xc0")
    bomb[i + 5 : i + 9] = b"\xff\xff\xff\xff"  # claims to be 65535 x 65535
    assert server.jpeg_size(bytes(bomb)) == (65535, 65535)
    png = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    j = small.index(b"\xff\xc0")
    pretend = b"\xff\xc0\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x11\x00"  # a header that says 16 x 16
    for odd in (b"\xff" + b"\x00\x02", b"\xff\x01\x00\x02", b"\xff\xd0\x00\x02", b"\xff\xda\x00\x02"):
        assert server.jpeg_size(small[:2] + odd + pretend + bytes(bomb[2:])) is None
        assert server.jpeg_size(small[:j] + odd + small[j:]) is None
    for junk in (b"", b"\xff\xd8", b"\xff\xd8\xff\xe0\x00\x00" + b"x" * 20, png, small[:20]):
        assert server.jpeg_size(junk) is None

    async def go():
        phone = server.Phone()
        await phone.attach(Socket())
        task = asyncio.create_task(phone.frame())
        await asyncio.sleep(0)
        phone.receive(b"\x02" + bytes(bomb))
        with pytest.raises(DeviceError, match="couldn't open"):
            await task

    asyncio.run(go())


def test_qr_code_only_for_an_address_a_phone_can_open(capsys):
    server.show_pairing("", "tok")
    out = capsys.readouterr().out
    assert "THIS computer" in out and "http://localhost:8765/#tok" in out and "\u2588" not in out
    server.show_pairing("https://laptop.example.ts.net/", "tok")
    out = capsys.readouterr().out
    assert "https://laptop.example.ts.net/#tok" in out and "\u2588" in out
    assert out.index("localhost") > out.rindex("\u2588") and "this computer's browser" in out  # said in words, not in the QR code


def status(host="laptop.example.ts.net:443", proxy="http://127.0.0.1:8765", https=True, **more):
    port = host.rpartition(":")[2]
    return {"TCP": {port: {"HTTPS": https}}, "Web": {host: {"Handlers": {"/": {"Proxy": proxy}}}}, **more}


@pytest.mark.parametrize(
    "given,url",
    [
        (status(), "https://laptop.example.ts.net"),
        (status("laptop.example.ts.net:8443"), "https://laptop.example.ts.net:8443"),
        (status(proxy="http://127.0.0.1:3000"), ""),  # some other app
        (status(https=False), ""),  # phones block the microphone there
        (status(AllowFunnel={"laptop.example.ts.net:443": True}), ""),  # open to the whole internet
        ({}, ""),
    ],
)
def test_the_phone_address_comes_from_tailscale(given, url):
    assert server.served_url(given) == url


def test_no_tailscale_means_no_address(monkeypatch):
    def missing(*_, **__):
        raise FileNotFoundError

    monkeypatch.setattr(server.subprocess, "run", missing)
    assert server.tailscale_url() == ""


def test_page_shows_the_conversation_and_reports_its_camera_side():
    async def go():
        phone, sock = server.Phone(), Socket()
        await phone.show("You", "nobody is connected")  # must not fail
        await phone.attach(sock)
        await phone.show("You", "<b>hi</b>")
        await phone.state("thinking")
        assert sock.sent == [{"type": "said", "who": "You", "text": "<b>hi</b>"}, {"type": "state", "value": "thinking"}]
        assert phone.here.is_set() and phone.faces_user is False
        for sent, side in ((True, True), ("yes", False), (True, True), (False, False)):
            phone.control({"type": "camera", "faces_user": sent})
            assert phone.faces_user is side

    asyncio.run(go())


def test_page_is_told_when_an_online_model_answers(setup):
    client, phone, pairing, _ = setup
    phone.online = "some-model"
    ws = hello(client, token=pairing.new_token())
    assert json.loads(ws.receive_text())["online"] == "some-model"
    ws.close()
