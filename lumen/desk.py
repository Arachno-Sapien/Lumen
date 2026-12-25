"""The dashboard: a window on this laptop that does everything the terminal and voice commands do."""

import asyncio
import base64
from collections import deque
import contextlib
from contextlib import aclosing
from datetime import datetime
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import statistics
import subprocess
import time
from typing import AsyncIterator, Awaitable, Callable
import webbrowser

import cv2
import httpx
import numpy as np
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from lumen import server
from lumen.config import Config, save
from lumen.devices import DeviceError
from lumen.vision import encode
from lumen.voices import CONFIG, VOICES

PAGE = Path(__file__).resolve().parent.parent / "dashboard"
PROFILE = Path(__file__).resolve().parent.parent / "data" / "window"
PORT = 8766  # its own port, because `tailscale serve` passes the phone page's port on to other devices
ORIGINS = {f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# What the settings page may change, and the values it may use.
SETTINGS: dict[str, Callable[[object], bool]] = {
    "voice": lambda v: v in {name for _, name in VOICES},
    "wake_word": lambda v: isinstance(v, bool),
    "hey_lumen": lambda v: isinstance(v, bool),
    "voice_interrupt": lambda v: isinstance(v, bool),
    "direction_style": lambda v: v in ("clock", "words"),
    "end_silence_ms": lambda v: type(v) is int and 200 <= v <= 2000,
    "volume": lambda v: type(v) is int and 10 <= v <= 100,
    "speed": lambda v: type(v) is int and 60 <= v <= 160,
    "camera_fov": lambda v: type(v) is int and 40 <= v <= 140,
}


def new_token() -> str:
    """Make the secret the window must show to be let in. It's new each time Lumen starts, so an old one is worth nothing.

    It's kept in Windows Credential Manager, where only this user's programs can read it, for a second click on the icon.
    """
    import keyring

    token = secrets.token_urlsafe(32)
    keyring.set_password("lumen", "window", token)
    return token


def current_token() -> str:
    import keyring

    return keyring.get_password("lumen", "window") or ""


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def ours(port: int) -> bool:
    """True if every program listening on a port belongs to this Windows user, so it may be shown the secret."""
    import psutil

    try:
        me = psutil.Process().username()
        owners = [psutil.Process(c.pid).username() for c in psutil.net_connections("tcp") if c.status == "LISTEN" and c.laddr.port == port]
    except (psutil.Error, ValueError):  # Windows doesn't say who owns another user's program
        return False
    return bool(owners) and all(owner == me for owner in owners)


def alert(text: str) -> None:
    """Show a message box, for problems that come before there is a window. Started from an icon, nothing else is visible."""
    print(text)
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "Lumen", 0x10)


def open_window(token: str) -> None:
    """Show the dashboard in a window of its own, without tabs or an address bar, or else in the default browser."""
    # Not "localhost", which can also mean ::1, where some other program could be listening.
    url = f"http://127.0.0.1:{PORT}/#{token}"  # after #, so it never reaches a server log
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for app in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            exe = Path(os.environ.get(base, "")) / app
            if exe.is_file():
                # Its own profile keeps the address out of the user's browsing history, and lets the window stay off the
                # NVIDIA card, whose memory the language model needs.
                subprocess.Popen([str(exe), f"--app={url}", "--window-size=1180,820", f"--user-data-dir={PROFILE}", "--force_low_power_gpu",
                                  "--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-extensions"])
                return
    webbrowser.open(url)


def start_ollama() -> subprocess.Popen | None:
    """Start Ollama's server, reachable from this laptop only. None if Ollama isn't installed."""
    exe = shutil.which("ollama") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe")
    try:
        return subprocess.Popen([exe, "serve"], env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"}, creationflags=_NO_WINDOW,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def speeds(log: Path, last: int = 20) -> dict:
    """Typical time from the end of a question to the start of the answer, from the turn log."""
    try:
        rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()[-200:]]
    except (OSError, ValueError):
        return {}
    rows = [r for r in rows if r.get("first_audio_ms") and not r.get("typed")]
    looks = [r["first_audio_ms"] for r in rows if r["route"] in ("look", "read_text")][-last:]
    talks = [r["first_audio_ms"] for r in rows if r["route"] not in ("look", "read_text", "find_object", "guide", "teach")][-last:]
    return {name: {"ms": round(statistics.median(v)), "n": len(v)} for name, v in (("talk", talks), ("look", looks)) if v}


class Desk:
    """What the dashboard shows and the buttons it offers. The voice loop fills in do, status and address."""

    def __init__(self, token: str) -> None:
        self._token = token
        self._socks: set[WebSocket] = set()
        self._said: deque[dict] = deque(maxlen=40)  # so a reopened window isn't empty; never stored
        self._picture: dict | None = None
        self._state = "starting"
        self._detail = "Starting"
        self._pressed = False
        self._left = time.monotonic() + 60.0  # time for the first window to open
        self.muted = False
        self.mic_problem = ""
        self.quit = asyncio.Event()
        self.do: dict[str, Callable[[dict], Awaitable[str | None]]] = {}
        self.status: Callable[[], Awaitable[dict]] | None = None
        self.busy: Callable[[], bool] = lambda: False  # True keeps Lumen running without a window

    async def send(self, kind: str, **fields) -> None:
        for sock in list(self._socks):
            try:
                await sock.send_text(json.dumps({"type": kind, **fields}))
            except (RuntimeError, WebSocketDisconnect):
                self._socks.discard(sock)

    async def goodbye(self) -> None:
        """Tell the window Lumen has closed, and let go of it."""
        await self.state("closed", "Lumen is closed. You can close this window.")
        for sock in list(self._socks):
            with contextlib.suppress(RuntimeError):
                await sock.close()

    async def show(self, who: str, text: str) -> None:
        self._said.append({"who": who, "text": text})
        await self.send("said", who=who, text=text)

    async def state(self, value: str, detail: str = "") -> None:
        self._state, self._detail = value, detail
        await self.send("state", value=value, detail=detail)

    async def picture(self, img: np.ndarray, box=None) -> None:
        """Show the picture Lumen just looked at, with the object it found. Only the newest is kept, in memory."""
        self._picture = {"jpeg": encode(img), "box": box and {"name": box.name, "x": box.cx - box.w / 2, "y": box.cy - box.h / 2, "w": box.w, "h": box.h}}
        await self.send("picture", **self._picture)

    def press(self) -> None:
        self._pressed, self.muted = True, False

    def take_press(self) -> bool:
        was, self._pressed = self._pressed, False
        return was

    async def _refresh(self) -> None:
        if self.status is not None and self._socks:
            await self.send("status", muted=self.muted, mic_problem=self.mic_problem, **await self.status())

    async def watch(self) -> None:
        """Keep the open window up to date, and stop Lumen once the window has been closed for a while."""
        while not self.quit.is_set():
            await self._refresh()
            if self._socks or self.busy():
                self._left = max(self._left, time.monotonic() + 8.0)
            elif time.monotonic() > self._left:
                self.quit.set()
            await asyncio.sleep(2.0)

    async def _handle(self, message: dict) -> None:
        if message.get("do") == "quit":  # works at any time, also while Lumen is still starting
            self.quit.set()
            return
        if not self.do:
            await self.send("problem", text="Lumen is still starting. Try again in a moment.")
            return
        action = self.do.get(str(message.get("do")))
        if action is None:
            return
        try:
            problem = await action(message)
        except (KeyError, TypeError, ValueError):
            problem = "That didn't work. Check what you entered and try again."
        if problem:
            await self.send("problem", text=problem)
        await self._refresh()

    async def _ws(self, sock: WebSocket) -> None:
        if sock.headers.get("origin") not in ORIGINS:  # no other website, and no phone, may use the dashboard
            await sock.close(1008)
            return
        await sock.accept()
        try:
            hello = json.loads(await asyncio.wait_for(sock.receive_text(), 5.0))
            ok = isinstance(hello, dict) and bool(self._token) and hmac.compare_digest(str(hello.get("token") or "").encode(), self._token.encode())
        except (TimeoutError, ValueError, KeyError, WebSocketDisconnect):
            ok = False
        if not ok:
            await asyncio.sleep(0.5)
            with contextlib.suppress(RuntimeError):
                await sock.close(4001, "open Lumen from its icon")
            return
        await sock.send_text(json.dumps({"type": "hello", "said": list(self._said), "state": self._state, "detail": self._detail,
                                         "picture": self._picture, "voices": [{"name": n, "id": v} for n, v in VOICES]}))
        self._socks.add(sock)
        tasks: set[asyncio.Task] = set()
        try:
            await self._refresh()
            while True:
                try:
                    data = json.loads(await sock.receive_text())
                except (ValueError, KeyError):
                    continue
                if isinstance(data, dict):
                    task = asyncio.create_task(self._handle(data))  # a slow button mustn't block the next one
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            self._socks.discard(sock)

    def app(self) -> Starlette:
        return Starlette(
            routes=[WebSocketRoute("/ws", self._ws), Mount("/", StaticFiles(directory=PAGE, html=True))],
            middleware=[Middleware(server.StrictHeaders)],
        )


class Either:
    """The phone while one is connected, otherwise this laptop. Has the methods of LaptopAudio and Camera."""

    def __init__(self, laptop, webcam, phone: server.Phone, desk: Desk, faces_user: bool) -> None:
        self.laptop, self.webcam, self.phone, self.desk = laptop, webcam, phone, desk
        self._faces_user = faces_user

    @property
    def latency(self) -> float:
        return self.phone.latency if self.phone.connected else self.laptop.latency

    @property
    def faces_user(self) -> bool:
        return self.phone.faces_user if self.phone.connected else self._faces_user

    def pressed(self) -> bool:
        return any([self.desk.take_press(), self.phone.pressed()])

    async def frames(self) -> AsyncIterator[np.ndarray]:
        while True:
            if self.phone.connected:
                with contextlib.suppress(TimeoutError):
                    yield await asyncio.wait_for(self.phone.block(), 0.5)
            elif self.desk.muted:
                await asyncio.sleep(0.05)
            else:
                try:
                    async with aclosing(self.laptop.frames()) as blocks:  # leaving this closes the microphone
                        async for block in blocks:
                            self.desk.mic_problem = ""
                            if self.phone.connected or self.desk.muted:
                                break
                            yield block
                except DeviceError as e:
                    self.desk.mic_problem, self.desk.muted = str(e), True

    async def play(self, audio: np.ndarray, rate: int) -> None:
        await (self.phone if self.phone.connected else self.laptop).play(audio, rate)

    def stop_playback(self) -> None:
        self.laptop.stop_playback()
        self.phone.stop_playback()

    async def frame(self) -> np.ndarray:
        img = await (self.phone if self.phone.connected else self.webcam).frame()
        await self.desk.picture(img)
        return img

    def mark(self, img: np.ndarray, box) -> None:
        asyncio.get_running_loop().create_task(self.desk.picture(img, box))

    def close(self) -> None:
        self.webcam.close()
        self.phone.close()


async def tailscale_serve() -> tuple[str, str]:
    """Make the phone page reachable. Returns (what to tell the user, a link to open if Tailscale wants approval)."""
    exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
    try:
        run = await asyncio.create_subprocess_exec(exe, "serve", "--bg", str(server.PORT), stdin=subprocess.DEVNULL,
                                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=_NO_WINDOW)
    except OSError:
        return "Tailscale isn't installed on this laptop yet.", "https://tailscale.com/download"
    said = ""
    with contextlib.suppress(TimeoutError):  # it waits for the approval, so don't wait for it to end
        async with asyncio.timeout(10):
            while line := await run.stdout.readline():
                said += line.decode(errors="replace")
                if link := re.search(r"https://login\.tailscale\.com/\S+", said):
                    return "Tailscale needs your approval once. Open the link, approve, then come back.", link[0]
    if await asyncio.to_thread(server.tailscale_url):
        return "", ""
    return "Tailscale didn't accept it. Open Tailscale, check that you're signed in, and try again.", ""


async def ollama_state(client: httpx.AsyncClient, model: str) -> str:
    """"stopped", "waiting" (running, model not loaded) or "ready"."""
    try:
        loaded = (await client.get("/api/ps", timeout=1.5)).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return "stopped"
    return "ready" if any(m.get("name") == model for m in loaded) else "waiting"


def health(turns: Path) -> dict:
    """Numbers for the health page. Blocking, so run it in a thread."""
    import psutil

    from lumen.bench import ollama_rss_mb, rss_mb, vram_mb

    try:
        vram = vram_mb()
    except Exception:  # no NVIDIA card
        vram = None
    battery = psutil.sensors_battery()
    return {
        "vram_mb": vram, "ram_mb": rss_mb() + ollama_rss_mb(),
        "battery": battery and {"percent": round(battery.percent), "plugged": bool(battery.power_plugged)},
        "speeds": speeds(turns),
    }


def change_setting(cfg: Config, key: str, value) -> None:
    """Check a setting and save it to config.toml."""
    if key not in SETTINGS or not SETTINGS[key](value):
        raise ValueError(key)
    save(CONFIG, key, value)


def reminder_from(message: dict, now: datetime) -> tuple[datetime, str]:
    due, text = datetime.fromisoformat(message["at"]), message["text"].strip()[:200]
    if due.tzinfo is not None or not text:
        raise ValueError("reminder")
    return due, text
