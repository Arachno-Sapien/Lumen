import asyncio
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumen.find import Box, coco_name, describe, moved

ROOT = Path(__file__).resolve().parent.parent


def at(cx, area=0.1, cy=0.5, name="cup"):
    return Box(name, 0.9, cx, cy, area**0.5, area**0.5)


@pytest.mark.parametrize(
    "cx,words",
    [(0.5, "straight ahead"), (0.62, "just right of 12 o'clock"), (0.38, "just left of 12 o'clock"),
     (0.97, "at 1 o'clock"), (0.03, "at 11 o'clock")],
)
def test_clock_uses_the_real_field_of_view(cx, words):
    assert words in describe(at(cx), [], fov=70, style="clock", facing_user=False)


def test_wide_camera_reaches_further_round_the_clock():
    assert "at 2 o'clock" in describe(at(0.99), [], fov=120, style="clock", facing_user=False)


def test_a_camera_facing_the_user_swaps_sides_and_never_says_oclock():
    said = describe(at(0.1), [], fov=70, style="clock", facing_user=True)
    assert "on your right" in said and "o'clock" not in said
    assert "on your left" in describe(at(0.9), [], fov=70, style="clock", facing_user=True)
    assert "on your left" in describe(at(0.1), [], fov=70, style="words", facing_user=False)


def test_distance_height_and_neighbour():
    assert "very close" in describe(at(0.5, 0.4), [], 70, "words", False)
    assert "further away" in describe(at(0.5, 0.01), [], 70, "words", False)
    assert "low down" in describe(at(0.5, 0.1, cy=0.9), [], 70, "words", False)
    near, far = at(0.6, name="laptop"), at(0.05, name="chair")
    assert "next to the laptop" in describe(at(0.5), [far, near], 70, "words", False)
    assert "next to" not in describe(at(0.5), [far], 70, "words", False)


@pytest.mark.parametrize(
    "said,name",
    [("phone", "cell phone"), ("my mug", "cup"), ("the TV remote", "remote"), ("sofa", "couch"), ("Chairs", "chair"),
     ("keys", None), ("insulin pen", None), ("water bottle", "bottle")],
)
def test_everyday_words_map_to_what_the_detector_knows(said, name):
    assert coco_name(said) == name


def test_motion_gate_skips_unchanged_frames():
    a = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    a = cv2.GaussianBlur(a, (0, 0), 25) * 4
    assert moved(None, a)[0]
    _, small = moved(None, a)
    assert not moved(small, np.clip(a.astype(int) + 2, 0, 255).astype(np.uint8))[0]
    assert moved(small, np.roll(a, 120, axis=1))[0]


@pytest.mark.slow
def test_detector_finds_the_cats_and_remotes():
    from lumen.find import Detector

    img = cv2.imread(str(ROOT / "data" / "models" / "coco-000000039769.jpg"))
    boxes = asyncio.run(Detector(ROOT / "data" / "models").boxes(img))
    names = [b.name for b in boxes]
    assert names.count("cat") == 2 and names.count("remote") == 2
    left_cat = min((b for b in boxes if b.name == "cat"), key=lambda b: b.cx)
    assert 0.2 < left_cat.cx < 0.35
