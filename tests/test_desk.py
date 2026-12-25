import asyncio
from datetime import datetime
import json

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from lumen import desk as D
from lumen import server
from lumen.config import Config, load
from lumen.devices import DeviceError
from lumen.find import Box

HERE = {"origin": "http://localhost:8766"}
TOKEN = "a-token-for-tests"


@pytest.fixture
def desk():
    return D.Desk(TOKEN)


def enter(client, token=TOKEN, headers=HERE):
    ws = client.websocket_connect("/ws", headers=headers)
    ws.__enter__()
    ws.send_text(json.dumps({"token": token}))
    return ws


def read(ws, kind):
    while (m := json.loads(ws.receive_text()))["type"] != kind:
        pass
    return m


def test_the_secret_is_new_for_every_start(monkeypatch):
    import keyring

    kept = {}
    monkeypatch.setattr(keyring, "set_password", lambda app, name, value: kept.update({(app, name): value}))
    monkeypatch.setattr(keyring, "get_password", lambda app, name: kept.get((app, name)))
    assert D.current_token() == ""
    first = D.new_token()
    assert D.current_token() == first and len(first) > 40
    assert D.new_token() != first and D.current_token() != first
    assert list(kept) == [("lumen", "window")]  # and the key to the notes is left alone


def test_an_empty_secret_never_opens_the_dashboard():
    with pytest.raises(WebSocketDisconnect):
        enter(TestClient(D.Desk("").app()), "").receive_text()


@pytest.mark.parametrize("token,headers", [("", HERE), ("guess", HERE), ("é", HERE), (None, HERE), (TOKEN, {}), (TOKEN, {"origin": "https://evil.example"}),
                                           (TOKEN, {"origin": "https://laptop.example.ts.net"}), (TOKEN, {"origin": "http://localhost:8765"})])
def test_only_the_window_opened_on_this_laptop_gets_in(desk, token, headers):
    called = []
    desk.do = {"wipe": called.append}
    with pytest.raises(WebSocketDisconnect):
        ws = enter(TestClient(desk.app()), token, headers)
        ws.send_text(json.dumps({"do": "wipe"}))
        ws.receive_text()
    assert called == [] and not desk._socks


def test_buttons_reach_lumen_and_problems_come_back(desk):
    seen = []

    async def ask(m):
        seen.append(m["text"])

    async def full(_):
        return "No room."

    desk.do = {"ask": ask, "full": full}
    ws = enter(TestClient(desk.app()))
    assert read(ws, "hello")["voices"]
    for junk in ("nonsense", "[]", '{"do": "unknown"}', '{"do": ["ask"]}'):
        ws.send_text(junk)
    ws.send_text(json.dumps({"do": "ask", "text": "hello"}))
    ws.send_text(json.dumps({"do": "full"}))
    assert read(ws, "problem")["text"] == "No room." and seen == ["hello"]
    ws.send_text(json.dumps({"do": "ask"}))  # a field is missing
    assert "didn't work" in read(ws, "problem")["text"]
    ws.close()


def test_lumen_can_be_closed_while_it_is_still_starting(desk):
    ws = enter(TestClient(desk.app()))
    ws.send_text(json.dumps({"do": "ask", "text": "hello"}))
    assert "still starting" in read(ws, "problem")["text"]
    ws.send_text(json.dumps({"do": "quit"}))
    for _ in range(100):
        if desk.quit.is_set():
            break
        import time

        time.sleep(0.01)
    assert desk.quit.is_set() and desk.do == {}
    ws.close()


def test_a_reopened_window_shows_the_conversation_so_far(desk):
    asyncio.run(desk.show("You", "<b>hi</b>"))
    asyncio.run(desk.state("thinking"))
    asyncio.run(desk.picture(np.zeros((48, 64, 3), np.uint8), Box("cup", 0.9, 0.5, 0.5, 0.2, 0.4)))
    ws = enter(TestClient(desk.app()))
    m = read(ws, "hello")
    assert m["said"] == [{"who": "You", "text": "<b>hi</b>"}] and m["state"] == "thinking"
    assert m["picture"]["box"] == {"name": "cup", "x": 0.4, "y": 0.3, "w": 0.2, "h": 0.4}
    ws.close()


def test_the_page_has_strict_headers_and_every_button_exists(desk):
    client = TestClient(desk.app())
    page = client.get("/")
    assert "default-src 'none'" in page.headers["content-security-policy"] and client.get("/lumen.ico").status_code == 200
    script = client.get("/app.js").text
    import re

    for name in set(re.findall(r'\$\("([\w-]+)"\)', script)):
        assert f'id="{name}"' in page.text, name
    for path in ("/../config.toml", "/..%2fdata%2fmemory.db"):
        assert client.get(path).status_code == 404


@pytest.mark.parametrize(
    "key,value,ok",
    [("voice", "en_GB-vctk-medium:p254", True), ("voice", "../../evil", False), ("wake_word", False, True), ("wake_word", "no", False),
     ("end_silence_ms", 700, True), ("end_silence_ms", 5, False), ("end_silence_ms", True, False), ("camera_fov", 90, True),
     ("direction_style", "words", True), ("api_base", "https://evil.example", False), ("provider", "openai", False)],
)
def test_settings_are_checked_before_they_are_saved(tmp_path, monkeypatch, key, value, ok):
    path = tmp_path / "config.toml"
    path.write_text("# wake_word = true   # example\n# camera_fov = 70\nlanguage = \"en\"\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    monkeypatch.setattr(D, "CONFIG", path)
    if ok:
        D.change_setting(Config(), key, value)
        D.change_setting(Config(), key, value)
        assert getattr(load(path), key) == value and path.read_text(encoding="utf-8").count(f"{key} =") == 1 and load(path).language == "en"
    else:
        with pytest.raises(ValueError):
            D.change_setting(Config(), key, value)
        assert path.read_text(encoding="utf-8") == before


def test_reminders_need_a_time_and_a_task():
    now = datetime(2026, 12, 25, 12, 0)
    assert D.reminder_from({"at": "2026-12-25T17:00", "text": " call Ali "}, now) == (datetime(2026, 12, 25, 17, 0), "call Ali")
    for bad in ({"at": "soon", "text": "x"}, {"at": "2026-12-25T17:00", "text": "  "}, {"at": "2026-12-25T17:00Z", "text": "x"}):
        with pytest.raises(ValueError):
            D.reminder_from(bad, now)


def test_typical_speed_leaves_out_typed_questions(tmp_path):
    log = tmp_path / "turns.jsonl"
    assert D.speeds(log) == {}
    rows = [{"route": "chat", "first_audio_ms": 1000}, {"route": "chat", "first_audio_ms": 9000, "typed": True},
            {"route": "look", "first_audio_ms": 3000}, {"route": "stop", "first_audio_ms": None}]
    log.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert D.speeds(log) == {"talk": {"ms": 1000, "n": 1}, "look": {"ms": 3000, "n": 1}}


class Laptop:
    latency = 0.2

    def __init__(self, broken=False):
        self.broken, self.open, self.opened = broken, False, 0

    async def frames(self):
        if self.broken:
            raise DeviceError("Microphone could not open.")
        self.open, self.opened = True, self.opened + 1
        try:
            while True:
                await asyncio.sleep(0.001)
                yield np.zeros(512, np.int16)
        finally:
            self.open = False

    def stop_playback(self):
        pass


def test_the_phone_takes_over_the_microphone_and_gives_it_back(desk):
    from test_server import Socket

    async def go():
        laptop, phone = Laptop(), server.Phone()
        either = D.Either(laptop, None, phone, desk, faces_user=True)
        frames = either.frames()
        assert (await anext(frames)).max() == 0 and laptop.open and either.faces_user
        sock = Socket()
        await phone.attach(sock)
        phone.receive(b"\x01" + np.full(512, 7, "<i2").tobytes())
        assert (await anext(frames)).max() == 7 and not laptop.open  # the laptop's microphone is really closed
        assert either.latency == phone.latency and not either.faces_user
        phone.detach(sock)
        assert (await asyncio.wait_for(anext(frames), 2)).max() == 0 and laptop.open

        desk.muted = True
        waiting = asyncio.create_task(anext(frames))
        await asyncio.sleep(0.05)
        assert not waiting.done() and not laptop.open
        desk.press()  # the lamp turns the microphone on again
        await asyncio.wait_for(waiting, 2)
        assert laptop.open and either.pressed() and not either.pressed()
        await frames.aclose()

    asyncio.run(go())


def test_a_missing_microphone_is_shown_instead_of_stopping_lumen(desk):
    async def go():
        frames = D.Either(Laptop(broken=True), None, server.Phone(), desk, True).frames()
        waiting = asyncio.create_task(anext(frames))
        await asyncio.sleep(0.05)
        assert desk.muted and "could not open" in desk.mic_problem and not waiting.done()
        waiting.cancel()

    asyncio.run(go())


def test_closing_the_window_stops_lumen_unless_the_phone_is_in_use(desk, monkeypatch):
    from types import SimpleNamespace

    clock, real = [1000.0], asyncio.sleep

    async def sleep(seconds):
        clock[0] += seconds
        await real(0)

    monkeypatch.setattr(D, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(D.asyncio, "sleep", sleep)
    desk._left = 1010.0
    desk.busy = lambda: clock[0] < 1200  # the phone is connected until then
    asyncio.run(desk.watch())
    assert desk.quit.is_set() and 1200 <= clock[0] < 1215


@pytest.mark.slow
def test_everything_can_be_done_from_the_dashboard(monkeypatch, tmp_path):
    """The real voice loop and models, with a silent microphone and a stock photo, driven only by the window's buttons."""
    import cv2

    import lumen.__main__ as app

    class Speaker(Laptop):
        async def play(self, audio, rate):
            played.append(rate)
            speaking.set()
            await asyncio.sleep(0.3)

    class Photo:
        async def frame(self):
            return cv2.imread(str(app.MODELS / "coco-000000039769.jpg"))

        def close(self):
            closed.append(True)

    async def keep(*_):
        pass

    played, closed, sent, speaking = [], [], [], asyncio.Event()
    (tmp_path / "turns.jsonl").touch()
    (tmp_path / "config.toml").write_text('voice = "en_GB-northern_english_male-medium"\n', encoding="utf-8")
    for name, value in {"LaptopAudio": Speaker, "Camera": Photo, "MEMORY_DB": tmp_path / "m.db", "stored_key": lambda: "0" * 64,
                        "TURNS_LOG": tmp_path / "turns.jsonl", "load": lambda _: load(tmp_path / "config.toml"), "release_brain": keep}.items():
        monkeypatch.setattr(app, name, value)
    monkeypatch.setattr(D, "CONFIG", tmp_path / "config.toml")
    monkeypatch.setattr(server, "PORT", 8877)
    monkeypatch.setattr(server, "tailscale_url", lambda: "https://laptop.example.ts.net")

    async def go():
        desk = D.Desk(TOKEN)

        async def send(kind, **fields):
            sent.append({"type": kind, **fields})

        desk.send = send
        loop = asyncio.create_task(app.run_loop(desk=desk))

        async def until(done, seconds=40):
            async with asyncio.timeout(seconds):
                while not done():
                    if loop.done():
                        loop.result()
                    await asyncio.sleep(0.05)

        def replies():
            return [m["text"] for m in desk._said if m["who"] == "Lumen"]

        await until(lambda: desk.do and desk._state == "listening")
        await desk.do["ask"]({"text": "Where is the remote?"})
        await until(lambda: any("remote" in t for t in replies()) and desk._state == "listening")
        assert desk._picture["box"]["name"] == "remote"

        await desk.do["add_note"]({"text": "the spare key is under the blue pot"})
        assert await desk.do["add_note"]({"text": "  "})
        await desk.do["ask"]({"text": "What do you remember about the spare key?"})
        await until(lambda: any("blue pot" in t for t in replies()))
        # Forgetting a note while Lumen is still reading it out.
        speaking.clear()
        await desk.do["ask"]({"text": "What do you remember about the spare key?"})
        await asyncio.wait_for(speaking.wait(), 20)
        await desk.do["delete_note"]({"id": (await desk.status())["notes"][0]["id"]})
        await until(lambda: desk._state == "listening")
        await desk.do["ask"]({"text": "Repeat that."})
        await until(lambda: "There's nothing to repeat." in replies() and desk._state == "listening")
        await desk.do["add_note"]({"text": "the spare key is under the blue pot"})

        assert await desk.do["add_reminder"]({"text": "x", "at": "2020-01-01T10:00"})
        await desk.do["add_reminder"]({"text": "call Ali", "at": "2099-01-01T10:00"})

        await desk.do["set"]({"key": "voice", "value": "en_GB-vctk-medium:p254"})
        await until(lambda: "This is how I sound now." in replies() and desk._state == "listening")
        await desk.do["set"]({"key": "wake_word", "value": False})
        await desk.do["set"]({"key": "end_silence_ms", "value": 800})
        assert not load(tmp_path / "config.toml").wake_word and load(tmp_path / "config.toml").hey_lumen  # one switch leaves the other alone

        s = await desk.status()
        assert [n["text"] for n in s["notes"]] == ["the spare key is under the blue pot"] and s["reminders"][0]["text"] == "call Ali"
        assert s["settings"]["voice"] == "en_GB-vctk-medium:p254" and s["settings"]["wake_word"] is False and s["ollama"] == "ready"
        assert load(tmp_path / "config.toml").end_silence_ms == 800

        await desk.do["pair"]({})
        code = next(m for m in sent if m["type"] == "pairing")
        assert code["link"].startswith("https://laptop.example.ts.net/#") and code["qr"].startswith("data:image/svg+xml")
        await desk.do["wipe"]({})
        assert (await desk.status())["notes"] == []
        await desk.do["camera_off"]({})
        assert closed and played
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)

    asyncio.run(go())
    rows = [json.loads(x) for x in (tmp_path / "turns.jsonl").read_text().splitlines()]
    assert [r["route"] for r in rows] == ["find_object", "recall", "recall", "repeat"] and all(r["typed"] for r in rows)


def test_the_secret_is_only_shown_to_this_users_programs(monkeypatch):
    import socket
    from types import SimpleNamespace

    import psutil

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert D.ours(port)  # this test is the one listening

        real = psutil.Process
        monkeypatch.setattr(psutil, "Process", lambda pid=None: real() if pid is None else SimpleNamespace(username=lambda: "PC\\someone else"))
        assert not D.ours(port)

        def hidden(pid=None):
            if pid is None:
                return real()
            raise psutil.AccessDenied(pid)

        monkeypatch.setattr(psutil, "Process", hidden)
        assert not D.ours(port)
    assert not D.ours(1)  # nobody is listening


def test_the_window_opens_the_exact_address(monkeypatch):
    ran = []
    monkeypatch.setattr(D.subprocess, "Popen", ran.append)
    monkeypatch.setattr(D.webbrowser, "open", lambda url: ran.append([url]))
    D.open_window("tok")
    assert len(ran) == 1 and any(f"http://127.0.0.1:{D.PORT}/#tok" in part for part in ran[0])
