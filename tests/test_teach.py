import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from lumen.config import Config
from lumen.devices import DeviceError
from lumen.find import Box
from lumen.memory import Memory
from lumen.teach import Finder, crop, held_object, proposals

BRIGHT = np.random.default_rng(0).integers(90, 255, (480, 640, 3), np.uint8)


class Eyes:
    """Stands in for the camera and both vision models."""

    def __init__(self, boxes=(), vector=0, img=BRIGHT):
        self.found, self.vector, self.img = list(boxes), vector, img

    async def frame(self):
        if self.img is None:
            raise DeviceError("The camera could not open.")
        return self.img

    async def boxes(self, img, threshold=0.5):
        return [b for b in self.found if b.score >= threshold]

    async def vectors(self, crops):
        return np.eye(384, dtype=np.float32)[[self.vector] * len(crops)]


@pytest.fixture
def mem(tmp_path):
    m = Memory(tmp_path / "m.db", "0" * 64)
    yield m
    m.close()


def finder(eyes, mem, **cfg):
    return Finder(eyes, eyes, eyes, mem, None, "", Config(**cfg))


def said(steps):
    async def go():
        return [s async for s in steps]

    return asyncio.run(go())


CUP = Box("cup", 0.9, 0.5, 0.5, 0.3, 0.3)


def test_finds_everyday_objects_and_counts_them(mem):
    f = finder(Eyes([CUP, CUP._replace(cx=0.1, score=0.7)]), mem, camera_faces_user=False)
    [out] = said(f.find("mug", "your"))
    assert out.startswith("I can see your mug, and 1 more like it. Straight ahead")


def test_teaching_stores_vectors_and_only_then_recognises(mem):
    eyes = Eyes([CUP], vector=3)
    f = finder(eyes, mem)
    assert "Got it" in said(f.teach("insulin pen", wait=0, frames=9, fps=1e6))[-1]
    assert mem.taught("my insulin pen") == "insulin pen" and mem.object_vectors("insulin pen").shape == (9, 384)
    mem._db.execute("DELETE FROM objects WHERE name = ''")  # this fake model sees the background as the same thing
    assert "I think I can see your insulin pen" in said(f.find("insulin pen", "your"))[0]
    eyes.vector = 7
    assert "don't see" in said(f.find("insulin pen", "your"))[0]


def test_teaching_refuses_dark_or_featureless_pictures(mem):
    for img in (BRIGHT // 40, np.full_like(BRIGHT, 200)):
        assert "clearly enough" in said(finder(Eyes([CUP], img=img), mem).teach("keys", wait=0, frames=9, fps=1e6))[-1]
    assert mem.objects() == []


def test_camera_trouble_is_explained(mem):
    f = finder(Eyes(img=None), mem)
    for steps in (f.find("cup", "the"), f.guide("cup", "the"), f.teach("keys", wait=0)):
        assert said(steps)[-1] == "The camera could not open."


def test_guide_announces_changes_and_stops(mem, monkeypatch):
    eyes, slept = Eyes([CUP]), []

    async def sleep(s, real=asyncio.sleep):
        slept.append(s)
        eyes.img = np.random.default_rng(len(slept)).integers(0, 255, (8, 8, 3), np.uint8).repeat(60, 0).repeat(80, 1)
        if len(slept) == 4:
            eyes.found = [CUP._replace(cx=0.95)]
        await real(0.01)

    monkeypatch.setattr("lumen.teach.asyncio.sleep", sleep)
    out = said(finder(eyes, mem, camera_faces_user=False).guide("cup", "the", seconds=0.3))
    assert "Straight ahead" in out[1] and any("1 o'clock" in s for s in out[2:]) and out[-1] == "I'll stop looking now."


def test_guide_needs_something_it_knows(mem):
    assert "this is my wallet" in said(finder(Eyes(), mem).guide("wallet", "your"))[0]


def test_crop_is_square_and_stays_square_at_the_edge():
    for cx in (0.5, 0.0, 1.0):
        c = crop(BRIGHT, Box("", 1, cx, 0.5, 0.1, 0.4))
        assert c.shape[0] == c.shape[1] > 100


def test_proposals_drop_duplicates_and_held_object_prefers_the_middle():
    twin = CUP._replace(cx=0.51, score=0.5)
    corner = Box("book", 0.95, 0.1, 0.1, 0.2, 0.2)
    assert proposals([CUP, twin, corner], 10) == [CUP, corner]
    assert held_object([corner, CUP]) == CUP and held_object([corner]).w == 0.5


def test_the_phone_decides_which_side_is_left(mem):
    eyes = Eyes([CUP._replace(cx=0.1)])
    f = finder(eyes, mem, camera_faces_user=True, direction_style="words")
    assert "On your right" in said(f.find("cup", "the"))[0]
    eyes.faces_user = False
    assert "On your left" in said(f.find("cup", "the"))[0]
