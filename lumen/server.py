"""Phone client: serves web/, pairs phones, and stands in for the laptop's mic, speaker and camera."""

import asyncio
import contextlib
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import time
from typing import AsyncIterator
from urllib.parse import urlparse

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from lumen.devices import DeviceError, put_drop_oldest

WEB = Path(__file__).resolve().parent.parent / "web"
PORT = 8765
TOKEN_SECONDS = 120.0
MAX_MESSAGE = 2 * 2**20
MIC, FRAME, VOICE = 0x01, 0x02, 0x81
_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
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
        self._era = 0

    def new_token(self) -> str:
        self._token, self._until = secrets.token_urlsafe(32), time.monotonic() + TOKEN_SECONDS
        self._era = self._memory.pairing_era()
        return self._token

    def redeem(self, token: str) -> str | None:
        """Swap a valid token for a device key. A token works once."""
        good = self._token is not None and time.monotonic() <= self._until and hmac.compare_digest(token.encode(), self._token.encode())
        if not good or self._era != self._memory.pairing_era():
            return None
        self._token = None
        key = secrets.token_urlsafe(32)
        self._memory.add_device(_hash(key))
        return key

    def known(self, key: str) -> bool:
        given = _hash(key)
        return any([hmac.compare_digest(given, h) for h in self._memory.devices()])


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Read width and height from a JPEG header, so a huge picture is refused before it's unpacked.

    Padding and markers without a length are legal before the size but phones don't write them. They are refused, because
    reading them differently from the decoder would let a huge picture claim to be small.
    """
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 <= len(data) and data[i] == 0xFF:
        marker, length = data[i + 1], int.from_bytes(data[i + 2 : i + 4])
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 7 : i + 9]), int.from_bytes(data[i + 5 : i + 7])
        if length < 2 or marker in (0x00, 0x01, 0xDA, 0xFF) or 0xD0 <= marker <= 0xD9:
            return None
        i += 2 + length
    return None


class Phone:
    """The connected phone, with the same methods as LaptopAudio and Camera."""

    latency = 0.1  # the page's playback buffer
    faces_user = False  # the page says which way its camera points when it opens it
    online = ""  # name of the online model that answers questions, if the user set one up

    def __init__(self) -> None:
        self._ws: WebSocket | None = None
        self._mic: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=62)
        self._frame: asyncio.Future | None = None
        self._pressed = False
        self._stop = asyncio.Event()
        self.here = asyncio.Event()  # set once a page has connected

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def pressed(self) -> bool:
        was, self._pressed = self._pressed, False
        return was

    async def attach(self, ws: WebSocket) -> None:
        old, self._ws = self._ws, ws
        while not self._mic.empty():  # sound from before this connection
            self._mic.get_nowait()
        self.here.set()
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
            size = jpeg_size(body)
            ok = size is not None and 0 < min(size) and max(size) <= 1920
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if ok else None
            if img is None:
                self._frame.set_exception(DeviceError("The phone sent a picture I couldn't open."))
            else:
                self._frame.set_result(img)

    def control(self, message: dict) -> None:
        if message.get("type") == "ptt":
            self._pressed = True
        elif message.get("type") == "camera":
            self.faces_user = message.get("faces_user") is True
        elif message.get("type") == "camera_error" and self._frame is not None and not self._frame.done():
            self._frame.set_exception(DeviceError("The phone's camera isn't available. Check its permission."))

    # What the voice loop uses.

    async def frames(self) -> AsyncIterator[np.ndarray]:
        while True:
            yield await self.block()

    async def block(self) -> np.ndarray:
        """The next 32 ms from the phone's microphone."""
        return await self._mic.get()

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

    async def show(self, who: str, text: str) -> None:
        """Put one line of the conversation on the page. It's never stored."""
        await self._send({"type": "said", "who": who, "text": text})

    async def state(self, value: str) -> None:
        await self._send({"type": "state", "value": value})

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


class StrictHeaders:
    """Add the security headers to every page response."""

    def __init__(self, app) -> None:
        self._app = app

    async def __call__(self, scope, receive, send) -> None:
        async def with_headers(message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *((k.lower().encode(), v.encode()) for k, v in _HEADERS.items())]
            await send(message)

        await self._app(scope, receive, with_headers if scope["type"] == "http" else send)


def build(phone: Phone, pairing: Pairing, origins: set[str], hello_seconds: float = 5.0, recheck: float = 3.0) -> Starlette:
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
        extra = {**({"device_key": new_key} if new_key else {}), **({"online": phone.online} if phone.online else {})}
        await sock.send_text(json.dumps({"type": "ready", **extra}))
        await phone.attach(sock)

        async def drop_when_unpaired() -> None:
            while pairing.known(new_key or key):
                await asyncio.sleep(recheck)
            phone.detach(sock)
            await sock.close(4001, "unpaired")

        watch = asyncio.create_task(drop_when_unpaired())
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
        except RuntimeError:  # closed from our side
            pass
        finally:
            watch.cancel()
            phone.detach(sock)

    return Starlette(
        routes=[WebSocketRoute("/ws", ws), Mount("/", StaticFiles(directory=WEB, html=True))],
        middleware=[Middleware(StrictHeaders)],
    )


def origins_for(phone_url: str) -> set[str]:
    local = {f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"}
    u = urlparse(phone_url)
    return local | ({f"{u.scheme}://{u.netloc}"} if phone_url else set())


async def serve(app: Starlette, port: int) -> None:
    """Listen on this laptop only. Tailscale Serve is what makes it reachable from the phone."""
    import uvicorn

    class Quiet(uvicorn.Server):
        def capture_signals(self):  # Ctrl+C belongs to the voice loop
            return contextlib.nullcontext()

    await Quiet(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False, lifespan="off", ws_max_size=MAX_MESSAGE)).serve()


def served_url(status: dict) -> str:
    """Find Lumen's private address in `tailscale serve status --json`. A page open to the whole internet doesn't count."""
    public = status.get("AllowFunnel") or {}
    for site, web in (status.get("Web") or {}).items():
        host, _, port = site.rpartition(":")
        target = ((web.get("Handlers") or {}).get("/") or {}).get("Proxy", "").rstrip("/")
        secure = ((status.get("TCP") or {}).get(port) or {}).get("HTTPS")
        if secure and not public.get(site) and target in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return f"https://{host}" + ("" if port == "443" else f":{port}")
    return ""


def tailscale_url() -> str:
    """Ask the Tailscale app on this laptop for the phone's address. Empty if it isn't set up."""
    exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
    try:
        out = subprocess.run([exe, "serve", "status", "--json"], capture_output=True, text=True, timeout=5).stdout
        return served_url(json.loads(out))
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
        return ""


def show_pairing(phone_url: str, token: str) -> None:
    if not phone_url:  # localhost on a phone means the phone itself, so a QR code would only mislead
        print("\nOpen this in a browser on THIS computer within 2 minutes:")
        print(f"http://localhost:{PORT}/#{token}")
        print("\nTo use a phone, set up Tailscale first (README, \"With a phone\") and start again.")
        print("A QR code will appear here.")
        return

    import segno

    link = f"{phone_url.rstrip('/')}/#{token}"  # after #, so it never reaches a server log
    print("\nPair a phone within 2 minutes. Scan this, or open the link:")
    segno.make(link).terminal(compact=True)
    print(link)
    print(f"Or use this computer's browser: http://localhost:{PORT}/#{token}")
