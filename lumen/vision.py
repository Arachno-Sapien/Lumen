"""Prepare camera frames for the vision model: size, quality checks and prompts."""

import base64

import cv2
import numpy as np

READ_PROMPT = (
    "Read out all the text you can see in this picture, word for word, in reading order. Do not explain it or add "
    "to it. If part of it can't be read clearly, say so. If there is no text, answer: I can't see any text."
)


def look_prompt(question: str) -> str:
    return (
        f"{question} Answer from this picture, which is what my camera sees right now. "
        "If the picture doesn't show the answer clearly, say that you can't tell."
    )


def shrink(img: np.ndarray, side: int = 640) -> np.ndarray:
    k = side / max(img.shape[:2])
    return img if k >= 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def encode(img: np.ndarray) -> str:
    """Return a base64 JPEG with the long side at most 640 px (docs/08 D8)."""
    return base64.b64encode(cv2.imencode(".jpg", shrink(img), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()


def problem(img: np.ndarray, reading: bool = False) -> str | None:
    """Return something to say instead of guessing from a bad picture, or None if it's usable."""
    gray = cv2.cvtColor(shrink(img), cv2.COLOR_BGR2GRAY)
    if gray.mean() < 25:
        return "It's too dark for me to see. Can you turn on a light?"
    # Only when reading: a bare wall is as smooth as a blurred photo, but it isn't a bad photo.
    if reading and cv2.Laplacian(gray, cv2.CV_64F).var() < 15:
        return "The picture is too blurry to read. Please hold it still, a little further from the camera."
    return None
