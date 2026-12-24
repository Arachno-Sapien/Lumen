"""Phone client: serves web/, pairs phones, and stands in for the laptop's mic, speaker and camera."""

import asyncio
import contextlib
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import time
from typing import AsyncIterator
from urllib.parse import urlparse

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
import numpy as np

from lumen.devices import DeviceError, put_drop_oldest

WEB = Path(__file__).resolve().parent.parent / "web"
PORT = 8765
TOKEN_SECONDS = 120.0
MAX_MESSAGE = 2 * 2**20
MIC, FRAME, VOICE = 0x01, 0x02, 0x81
_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src data:; "
                               "worker-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Permissions-Policy": "camera=(self), microphone=(self)",
}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Pairing:
    """One-time tokens for new phones, and long-lived keys for known ones."""

    def __init__(self, memory) -> None:
        self._memory = memory
        self._token: str | None = None
        self._until = 0.0

    def new_token(self) -> str:
        self._token, self._until = secrets.token_urlsafe(32), time.monotonic() + TOKEN_SECONDS
        return self._token

    def redeem(self, token: str) -> str | None:
        """Swap a valid token for a device key. A token works once."""
        good = self._token is not None and time.monotonic() <= self._until and hmac.compare_digest(token.encode(), self._token.encode())
        if not good:
            return None
        self._token = None
        key = secrets.token_urlsafe(32)
        self._memory.add_device(_hash(key))
        return key

    def known(self, key: str) -> bool:
        given = _hash(key)
        return any([hmac.compare_digest(given, h) for h in self._memory.devices()])


class Phone:
    """The connected phone, with the same methods as LaptopAudio and Camera."""

    latency = 0.1  # the page's playback buffer

    def __init__(self) -> None:
        self._ws: WebSocket | None = None
        self._mic: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=62)
        self._frame: asyncio.Future | None = None
        self._pressed = False
        self._stop = asyncio.Event()

    def pressed(self) -> bool:
        was, self._pressed = self._pressed, False
        return was

    async def attach(self, ws: WebSocket) -> None:
        old, self._ws = self._ws, ws
        if old is not None:
            with contextlib.suppress(Exception):
                await old.close(4000, "another phone connected")

    def detach(self, ws: WebSocket) -> None:
        if self._ws is ws:
            self._ws = None
            self._stop.set()
            if self._frame is not None and not self._frame.done():
                self._frame.set_exception(DeviceError("The phone disconnected."))

    async def _send(self, message: dict | bytes) -> bool:
        if self._ws is None:
            return False
        try:
            await (self._ws.send_bytes(message) if isinstance(message, bytes) else self._ws.send_text(json.dumps(message)))
            return True
        except (RuntimeError, WebSocketDisconnect):
            return False

    def receive(self, data: bytes) -> None:
        """Handle one binary message from the page. Anything malformed is ignored."""
        kind, body = data[:1], data[1:]
        if kind == bytes([MIC]) and len(body) == 1024:
            put_drop_oldest(self._mic, np.frombuffer(body, dtype="<i2"))
        elif kind == bytes([FRAME]) and self._frame is not None and not self._frame.done():
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
            if img is None or max(img.shape[:2]) > 1920:
                self._frame.set_exception(DeviceError("The phone sent a picture I couldn't open."))
            else:
                self._frame.set_result(img)

    def control(self, message: dict) -> None:
        if message.get("type") == "ptt":
            self._pressed = True
        elif message.get("type") == "camera_error" and self._frame is not None and not self._frame.done():
            self._frame.set_exception(DeviceError("The phone's camera isn't available. Check its permission."))

    # What the voice loop uses.

    async def frames(self) -> AsyncIterator[np.ndarray]:
        while True:
            yield await self._mic.get()

    async def play(self, audio: np.ndarray, rate: int) -> None:
        if len(audio) == 0:
            return
        self._stop.clear()
        await self._send({"type": "state", "value": "speaking", "rate": rate})
        if not await self._send(bytes([VOICE]) + audio.astype("<i2").tobytes()):
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), len(audio) / rate)
        await self._send({"type": "state", "value": "listening"})

    def stop_playback(self) -> None:
        self._stop.set()
        asyncio.get_running_loop().create_task(self._send({"type": "stop_audio"}))

    async def frame(self) -> np.ndarray:
        self._frame = asyncio.get_running_loop().create_future()
        if not await self._send({"type": "frame_request"}):
            raise DeviceError("No phone is connected.")
        try:
            return await asyncio.wait_for(self._frame, 8.0)
        except TimeoutError:
            raise DeviceError("The phone didn't send a picture in time.") from None

    def close(self) -> None:
        with contextlib.suppress(RuntimeError):  # no running loop at shutdown
            asyncio.get_running_loop().create_task(self._send({"type": "camera_off"}))


def build(phone: Phone, pairing: Pairing, origins: set[str], hello_seconds: float = 5.0) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers.update(_HEADERS)
        return response

    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        if sock.headers.get("origin") not in origins:
            await sock.close(1008)
            return
        await sock.accept()
        try:
            hello = json.loads(await asyncio.wait_for(sock.receive_text(), hello_seconds))
            token, key = str(hello.get("token") or ""), str(hello.get("device_key") or "")
        except (TimeoutError, ValueError, AttributeError, KeyError, WebSocketDisconnect):
            with contextlib.suppress(RuntimeError):
                await sock.close(1008)
            return
        new_key = pairing.redeem(token) if token else None
        if new_key is None and not (key and pairing.known(key)):
            await asyncio.sleep(0.5)
            await sock.close(4001, "not paired")
            return
        await sock.send_text(json.dumps({"type": "ready", **({"device_key": new_key} if new_key else {})}))
        await phone.attach(sock)
        try:
            while True:
                message = await sock.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes"):
                    phone.receive(message["bytes"])
                elif message.get("text"):
                    try:
                        data = json.loads(message["text"])
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        phone.control(data)
        finally:
            phone.detach(sock)

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


def origins_for(phone_url: str) -> set[str]:
    local = {f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"}
    u = urlparse(phone_url)
    return local | ({f"{u.scheme}://{u.netloc}"} if phone_url else set())


async def serve(app: FastAPI) -> None:
    """Listen on this laptop only. Tailscale Serve is what makes it reachable from the phone."""
    import uvicorn

    class Quiet(uvicorn.Server):
        def capture_signals(self):  # Ctrl+C belongs to the voice loop
            return contextlib.nullcontext()

    await Quiet(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning", access_log=False, ws_max_size=MAX_MESSAGE)).serve()


def show_pairing(url: str, token: str) -> None:
    import segno

    link = f"{url.rstrip('/')}/#{token}"  # after #, so it never reaches a server log
    print("\nPair a phone within 2 minutes. Scan this, or open the link:")
    segno.make(link).terminal(compact=True)
    print(link)
