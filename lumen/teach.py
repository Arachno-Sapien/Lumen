"""Search for objects by voice, and learn personal ones from a few seconds of camera frames."""

import asyncio
from typing import AsyncIterator

import cv2
import numpy as np

from lumen.config import profile
from lumen.devices import DeviceError, keep_loaded, on_battery
from lumen.find import Box, coco_name, describe, ground, moved
from lumen.memory import sentence
from lumen.vision import problem

# Tuned on drawn objects only (scripts/teach_simulation.py): 31 of 50 found, 3 of 50 false. Retune on real ones.
MATCH = 0.4  # least similarity to a taught object
MARGIN = 0.03  # and how much it must beat the background and every other taught object by


def crop(img: np.ndarray, b: Box, pad: float = 0.02) -> np.ndarray:
    """Cut out a square around a box, so nothing is squashed before it's compared."""
    h, w = img.shape[:2]
    half = max(b.w * w, b.h * h) * (0.5 + pad)
    x, y, half = int(b.cx * w), int(b.cy * h), max(8, int(half))
    edge = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_REPLICATE)
    return edge[y : y + 2 * half, x : x + 2 * half]


def _overlap(p: Box, q: Box) -> float:
    ix = max(0.0, min(p.cx + p.w / 2, q.cx + q.w / 2) - max(p.cx - p.w / 2, q.cx - q.w / 2))
    iy = max(0.0, min(p.cy + p.h / 2, q.cy + q.h / 2) - max(p.cy - p.h / 2, q.cy - q.h / 2))
    return ix * iy / (p.w * p.h + q.w * q.h - ix * iy)


def proposals(boxes: list[Box], most: int) -> list[Box]:
    """Distinct boxes worth a closer look. The detector outlines things well even when it can't name them."""
    keep: list[Box] = []
    for b in boxes:
        if 0.002 < b.w * b.h < 0.5 and all(_overlap(b, k) < 0.6 for k in keep):
            keep.append(b)
            if len(keep) == most:
                break
    return keep


def held_object(boxes: list[Box]) -> Box:
    """The box the user is most likely showing: a clear one near the middle, or simply the middle."""
    middle = [b for b in proposals(boxes, 32) if abs(b.cx - 0.5) < 0.15 and abs(b.cy - 0.5) < 0.2 and b.w * b.h > 0.01 and b.name != "person"]
    return max(middle, key=lambda b: b.score * (b.w * b.h) ** 0.5, default=Box("", 0, 0.5, 0.5, 0.5, 0.5))


def sharp(img: np.ndarray) -> float:
    return cv2.Laplacian(cv2.cvtColor(cv2.resize(img, (224, 224)), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


class Finder:
    """Everything needed to answer "where is my ...?"."""

    def __init__(self, camera, detector, embedder, memory, client, model: str, cfg) -> None:
        self.camera, self.detector, self.embedder, self.memory = camera, detector, embedder, memory
        self.client, self.model, self.cfg = client, model, cfg

    def _where(self, box: Box, others: list[Box]) -> str:
        c = self.cfg
        facing = getattr(self.camera, "faces_user", c.camera_faces_user)  # a phone says which way its camera points
        return describe(box, [o for o in others if o is not box], c.camera_fov, c.direction_style, facing)

    async def locate_taught(self, name: str, img: np.ndarray, boxes: list[Box]) -> Box | None:
        places = proposals(boxes, 32)
        if not places:
            return None
        v = await self.embedder.vectors([crop(img, b) for b in places])

        def likeness(known: str) -> np.ndarray:  # mean of the three closest views is steadier than the closest
            views = self.memory.object_vectors(known)
            return np.sort(v @ views.T, axis=1)[:, -3:].mean(axis=1) if len(views) else np.full(len(v), -1.0)

        score = likeness(name)
        rival = np.max([likeness(n) for n in ["", *self.memory.objects()] if n != name], axis=0)
        best = int(np.where(score - rival >= MARGIN, score, -1).argmax())
        if score[best] < MATCH or score[best] - rival[best] < MARGIN:
            return None
        return places[best]._replace(name=name, score=float(score[best]))

    async def look_for(self, name: str, img: np.ndarray, deep: bool = True) -> tuple[Box | None, list[Box], bool]:
        """Return (box or None, everything detected, whether to sound sure)."""
        box, others, certain = await self._look_for(name, img, deep)
        if box and hasattr(self.camera, "mark"):  # the dashboard shows what was found
            self.camera.mark(img, box)
        return box, others, certain

    async def _look_for(self, name: str, img: np.ndarray, deep: bool) -> tuple[Box | None, list[Box], bool]:
        taught, known = self.memory.taught(name), coco_name(name)
        boxes = await self.detector.boxes(img, 0.02)
        sure = [b for b in boxes if b.score >= 0.5]
        if taught:
            return await self.locate_taught(taught, img, boxes), sure, False
        if known:
            hits = [b for b in sure if b.name == known]
            if hits:
                return hits[0], sure, True
        if deep:
            return await ground(name, img, self.client, self.model, keep_loaded(profile(self.cfg)["keep_alive"])), sure, False
        return None, sure, True

    async def find(self, name: str, whose: str) -> AsyncIterator[str]:
        try:
            img = await self.camera.frame()
        except DeviceError as e:
            yield str(e)
            return
        if bad := problem(img):
            yield bad
            return
        box, others, certain = await self.look_for(name, img)
        if box is None:
            yield f"I don't see {whose} {name}. Try moving the camera slowly."
            if not self.memory.taught(name) and coco_name(name) is None:
                yield f"You can teach me what it looks like. Hold it up and say: this is my {name}."
            return
        same = sum(o.name == box.name for o in others)
        if certain:
            yield f"I can see {whose} {name}{f', and {same - 1} more like it' if same > 1 else ''}. {sentence(self._where(box, others))}."
        else:
            yield f"I think I can see {whose} {name}, but I'm not sure. {sentence(self._where(box, others))}."

    async def guide(self, name: str, whose: str, seconds: float = 60.0) -> AsyncIterator[str]:
        """Keep looking and say when the object appears or moves. Enter or the wake word stops it."""
        if not self.memory.taught(name) and coco_name(name) is None:
            yield f"I can only keep looking for things I know well. Hold it up and say: this is my {name}."
            return
        yield f"Looking for {whose} {name}. Move the camera slowly. Press Enter to stop."
        loop = asyncio.get_running_loop()
        end, last_small, last_said, misses = loop.time() + seconds, None, None, 0
        while loop.time() < end:
            try:
                img = await self.camera.frame()
            except DeviceError as e:
                yield str(e)
                return
            changed, small = moved(last_small, img)
            if changed:
                last_small = small
                box, others, _ = await self.look_for(name, img, deep=False)
                where = self._where(box, others) if box else None
                misses = 0 if box else misses + 1
                if where and where != last_said:
                    last_said = where
                    yield f"{sentence(where)}."
                    await asyncio.sleep(2.0)  # let it be heard before looking again
                elif last_said and misses == 4:
                    last_said = None
                    yield "I lost it."
            await asyncio.sleep(1.0 if on_battery() else 0.5)
        yield "I'll stop looking now."

    async def teach(self, name: str, wait: float = 5.0, frames: int = 20, fps: float = 4.0) -> AsyncIterator[str]:
        """Learn an object from about five seconds of frames. Keeps vectors, never pictures."""
        yield f"Hold your {name} in front of the camera and turn it slowly. Starting now."
        await asyncio.sleep(wait)  # the instruction has to be heard first
        views, edges = [], []
        try:
            for _ in range(frames):
                img = await self.camera.frame()
                if problem(img) is None:
                    box = held_object(await self.detector.boxes(img, 0.02))
                    views.append(crop(img, box))
                    x = 1 / 6 if len(edges) % 2 else 5 / 6
                    edges.append(crop(img, Box("", 0, x, 1 / 6, 1 / 3, 1 / 3), 0))
                await asyncio.sleep(1 / fps)
        except DeviceError as e:
            yield str(e)
            return
        good = [i for i, v in enumerate(views) if sharp(v) > 8]
        if len(good) < 8:
            yield "I couldn't see it clearly enough. Please try again with more light, and turn it more slowly."
            return
        vectors = await self.embedder.vectors([views[i] for i in good] + [edges[i] for i in good])
        self.memory.save_object(name, vectors[: len(good)], vectors[len(good) :])
        yield f"Got it. I'll recognise your {name} now."
