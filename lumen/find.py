"""Find objects in a camera frame and say where they are."""

import asyncio
import json
import math
from pathlib import Path
import re
import threading
from typing import NamedTuple

import cv2
import httpx
import numpy as np

from lumen.devices import on_battery
from lumen.vision import encode

# COCO category ids, which have gaps.
COCO = dict(zip(
    [*range(1, 12), *range(13, 26), 27, 28, *range(31, 45), *range(46, 66), 67, 70, *range(72, 83), *range(84, 91)],
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,"
    "bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,"
    "snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,"
    "fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,"
    "refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush".split(","),
    strict=True,
))
_ALSO = {
    "phone": "cell phone", "mobile": "cell phone", "mobile phone": "cell phone", "smartphone": "cell phone", "mug": "cup",
    "sofa": "couch", "settee": "couch", "television": "tv", "telly": "tv", "tv remote": "remote", "remote control": "remote",
    "fridge": "refrigerator", "table": "dining table", "plant": "potted plant", "bag": "handbag", "rucksack": "backpack",
    "schoolbag": "backpack", "bike": "bicycle", "hairdryer": "hair drier", "computer": "laptop", "water bottle": "bottle",
    "people": "person", "someone": "person", "anyone": "person", "teddy": "teddy bear", "basin": "sink",
}


class Box(NamedTuple):
    """One object. Centre and size are fractions of the frame."""

    name: str
    score: float
    cx: float
    cy: float
    w: float
    h: float


def coco_name(said: str) -> str | None:
    """Map everyday words to a class the detector knows, or None."""
    word = re.sub(r"^(?:my|the|a|an|any|some)\s+", "", said.lower().strip(" .?!"))
    names = set(COCO.values())
    for w in (word, word.removesuffix("s"), word.removesuffix("es")):
        if w in _ALSO or w in names:
            return _ALSO.get(w, w)
    return None


def _direction(cx: float, fov: float, style: str, facing_user: bool) -> str:
    angle = math.degrees(math.atan((2 * cx - 1) * math.tan(math.radians(fov / 2))))
    if facing_user:  # the user looks into the camera, so its left is their right
        angle = -angle
    side = "right" if angle > 0 else "left"
    if abs(angle) < 6:
        return "in the middle, in front of the camera" if facing_user else "straight ahead"
    if style == "clock" and not facing_user:
        hour = round(angle / 30) % 12 or 12
        return f"just {side} of 12 o'clock" if hour == 12 else f"at {hour} o'clock"
    return f"slightly to your {side}" if abs(angle) < 14 else f"on your {side}"


def describe(box: Box, others: list[Box], fov: float, style: str, facing_user: bool) -> str:
    """Say where a box is: direction, distance, height and a neighbour."""
    area = box.w * box.h
    words = [_direction(box.cx, fov, style, facing_user)]
    words.append("very close" if area > 0.25 else "close" if area > 0.05 else "further away")
    if box.cy < 0.33:
        words.append("high up")
    elif box.cy > 0.67:
        words.append("low down")

    def gap(o: Box) -> float:
        return math.hypot(max(0, abs(o.cx - box.cx) - (o.w + box.w) / 2), max(0, abs(o.cy - box.cy) - (o.h + box.h) / 2))

    near = [o for o in others if o.name != box.name and gap(o) < 0.05 and o.w * o.h < 0.5]
    if near:
        words.append(f"next to the {min(near, key=lambda o: math.hypot(o.cx - box.cx, o.cy - box.cy)).name}")
    return ", ".join(words)


def moved(last: np.ndarray | None, img: np.ndarray) -> tuple[bool, np.ndarray]:
    """Cheap check so guide mode only looks again when the picture changes."""
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA)
    return last is None or float(np.mean(cv2.absdiff(last, small))) > 4.0, small


_compiling = threading.Lock()  # one at a time: Lumen once crashed inside the graphics driver with two going (docs/08)


def compiled(models: Path, file: str, shape: list[int] | None = None):
    """Compile a vision model for the Intel iGPU, or two CPU threads without one."""
    import openvino as ov

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(models / "ov-cache")})
    model = core.read_model(models / file)
    if shape:
        model.reshape(shape)
    intel = [d for d in core.available_devices if d.startswith("GPU") and "Intel" in core.get_property(d, "FULL_DEVICE_NAME")]
    with _compiling:
        return core.compile_model(model, intel[0], {}) if intel else core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": 2})


class Net:
    """A vision model that loads on first use and unloads after idle_s without work."""

    def __init__(self, models: Path, file: str, shape: list[int] | None = None, idle_s: float = 300.0) -> None:
        self._args = models, file, shape
        self._idle_s = idle_s
        self._net = None
        self._lock = threading.Lock()
        self._timer: asyncio.TimerHandle | None = None

    def load(self) -> None:
        with self._lock:
            if self._net is None:
                self._net = compiled(*self._args)

    def unload(self) -> None:
        with self._lock:
            self._net = None

    def _infer(self, x: np.ndarray) -> list[np.ndarray]:
        with self._lock:
            if self._net is None:
                self._net = compiled(*self._args)
            out = self._net(x)
            return [out[o].copy() for o in self._net.outputs]

    async def run(self, x: np.ndarray) -> list[np.ndarray]:
        if self._timer is not None:
            self._timer.cancel()
        try:
            return await asyncio.to_thread(self._infer, x)
        finally:
            self._timer = asyncio.get_running_loop().call_later(min(self._idle_s, 60.0) if on_battery() else self._idle_s, self.unload)


def _pixels(img: np.ndarray, side: int) -> np.ndarray:
    x = cv2.cvtColor(cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) / 255.0
    return ((x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).transpose(2, 0, 1).astype(np.float32)


class Detector:
    """RF-DETR Nano: the 80 everyday COCO classes."""

    def __init__(self, models: Path) -> None:
        self.net = Net(models, "rfdetr-nano/rfdetr-nano.onnx")

    async def boxes(self, img: np.ndarray, threshold: float = 0.5) -> list[Box]:
        """Objects in the picture, most certain first."""
        dets, logits = await self.net.run(_pixels(img, 384)[None])
        scores = 1 / (1 + np.exp(-logits[0]))
        best = scores.argmax(axis=1)
        found = [Box(COCO[int(c)], float(scores[i, c]), *map(float, dets[0][i])) for i, c in enumerate(best)
                 if scores[i, c] >= threshold and int(c) in COCO]
        return sorted(found, key=lambda b: -b.score)


class Embedder:
    """DINOv2-small: one unit vector per crop, for recognising taught objects."""

    BATCH = 16

    def __init__(self, models: Path) -> None:
        self.net = Net(models, "dinov2-small.onnx", [self.BATCH, 3, 224, 224])

    async def vectors(self, crops: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(crops), self.BATCH):
            x = np.stack([_pixels(c, 224) for c in crops[i : i + self.BATCH]])
            pad = np.zeros((self.BATCH - len(x), *x.shape[1:]), np.float32)  # the model has a fixed batch size
            out.append((await self.net.run(np.concatenate([x, pad])))[0][: len(x)])
        return np.concatenate(out)


async def _ask_json(
    client: httpx.AsyncClient, model: str, img: np.ndarray, question: str, properties: dict, keep_alive: int | str
) -> dict | None:
    schema = {"type": "object", "properties": properties, "required": list(properties)}
    body = {
        "model": model, "stream": False, "keep_alive": keep_alive, "format": schema,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 60},
        "messages": [{"role": "user", "images": [encode(img)], "content": question}],
    }
    try:
        r = await client.post("/api/chat", json=body)
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None


async def ground(name: str, img: np.ndarray, client: httpx.AsyncClient, model: str, keep_alive: int | str = -1) -> Box | None:
    """Ask the vision model for an object the detector doesn't know. Less reliable, so say "I think"."""
    out = await _ask_json(
        client, model, img,
        f"Is there really a {name} in this picture? If it is not clearly visible, answer visible: false and [0, 0, 0, 0]. "
        "If it is, give its bounding box.",
        {"visible": {"type": "boolean"}, "bbox_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}},
        keep_alive,
    )
    if not out or not out["visible"]:
        return None
    x1, y1, x2, y2 = (min(max(v, 0), 1000) / 1000 for v in out["bbox_2d"])
    if x2 - x1 < 0.01 or y2 - y1 < 0.01:
        return None
    # Look again, closer: asked for keys, the model will happily point at a remote.
    h, w = img.shape[:2]
    px, py = (x2 - x1) * 0.15, (y2 - y1) * 0.15
    close = img[int(max(0, y1 - py) * h) : int(min(1, y2 + py) * h) + 1, int(max(0, x1 - px) * w) : int(min(1, x2 + px) * w) + 1]
    k = max(1.0, 320 / max(close.shape[:2]))
    second = await _ask_json(
        client, model, cv2.resize(close, None, fx=k, fy=k), f"What is the main object in this picture? Could it be called a {name}?",
        {"object": {"type": "string"}, "is_it": {"type": "boolean"}}, keep_alive,
    )
    if not second or not second["is_it"]:
        return None
    return Box(name, 0.0, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
