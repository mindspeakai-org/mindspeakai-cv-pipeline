"""What someone is wearing, as colours: to tell who is who just after people cross.

A look is the colours of someone's upper body, and of their legs, as two histograms. It says
"the same clothes as a moment ago", never who someone is: two people can wear the same, and
everyone changes clothes. So it is only ever compared with looks from the last few seconds, kept in
memory while they are being watched, and what it suggests is called likely until a face agrees
(`room`).
"""

import cv2
import numpy as np

from .pose import Pose

SHOULDERS, HIPS = (11, 12), (23, 24)
LEAST = 6  # pixels: a part narrower or lower than this says nothing
LIGHT, COLOUR = 8, 12  # histogram bins: lightness, and each of Lab's two colour axes
UPPER_SHARE = 0.65  # legs count for less: they are hidden more, and change as people sit


def look(image: np.ndarray, box: tuple, pose: Pose | None = None) -> np.ndarray | None:
    """The colours someone wears, as (2, bins): upper body, legs. A part not seen is all zeros.

    With a pose, the upper body is what lies between shoulders and hips, whatever the posture;
    without one it is where it would be if they stood. None if their upper body can't be seen.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    width, height = x2 - x1, y2 - y1
    upper = _torso(pose)
    if upper is None:
        upper = (x1 + 0.3 * width, y1 + 0.2 * height, x2 - 0.3 * width, y1 + 0.45 * height)
    legs = (x1 + 0.3 * width, y1 + 0.55 * height, x2 - 0.3 * width, y1 + 0.85 * height)
    top = _colours(image, upper)
    if top is None:
        return None
    bottom = _colours(image, legs)
    return np.stack([top, np.zeros_like(top) if bottom is None else bottom])


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two looks are, from 0 to 1 (the Bhattacharyya coefficient of their colours)."""
    upper, legs = (np.sqrt(a * b).sum(axis=1)).tolist()
    if not (a[1].any() and b[1].any()):
        return upper
    return UPPER_SHARE * upper + (1 - UPPER_SHARE) * legs


def picture(image: np.ndarray, box: tuple, size: tuple[int, int]) -> np.ndarray | None:
    """What a box shows, small (`size`), grey, blurred and normalised for brightness: the mean
    difference between two of these says whether what is there changed. None if hardly in view.
    """
    height, width = image.shape[:2]
    x1, y1 = max(0, round(box[0])), max(0, round(box[1]))
    x2, y2 = min(width, round(box[2])), min(height, round(box[3]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    grey = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    return (small - small.mean()) / (small.std() + 8)


def patch(image: np.ndarray, box: tuple, size: tuple[int, int]) -> np.ndarray | None:
    """What a box shows, small (`size`), blurred and in CIELAB, its lightness counted from the
    middle one so that a camera adjusting its exposure changes little: the distance between two
    of these, in the middle, says whether the thing there is still there. None if hardly in view.
    """
    height, width = image.shape[:2]
    x1, y1 = max(0, round(box[0])), max(0, round(box[1]))
    x2, y2 = min(width, round(box[2])), min(height, round(box[3]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    small = cv2.resize(image[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lab = cv2.GaussianBlur(lab, (3, 3), 0)
    lab[..., 0] -= np.median(lab[..., 0])
    return lab


def colours(image: np.ndarray, box: tuple) -> np.ndarray | None:
    """The colours in the middle of a box, to tell two things of one kind apart."""
    x1, y1, x2, y2 = (float(v) for v in box)
    width, height = x2 - x1, y2 - y1
    middle = (x1 + 0.2 * width, y1 + 0.2 * height, x2 - 0.2 * width, y2 - 0.2 * height)
    return _colours(image, middle)


def _torso(pose: Pose | None) -> tuple | None:
    if pose is None or not all(pose.seen(i) for i in SHOULDERS + HIPS):
        return None
    points = pose.points[list(SHOULDERS + HIPS), :2]
    (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
    return (x1, y1, x2, y2) if x2 - x1 >= LEAST and y2 - y1 >= LEAST else None


def _colours(image: np.ndarray, part: tuple) -> np.ndarray | None:
    height, width = image.shape[:2]
    x1, y1 = max(0, round(part[0])), max(0, round(part[1]))
    x2, y2 = min(width, round(part[2])), min(height, round(part[3]))
    if x2 - x1 < LEAST or y2 - y1 < LEAST:
        return None
    lab = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2LAB)
    light = cv2.calcHist([lab], [0], None, [LIGHT], [0, 256])
    # Clothes and rooms are mostly near grey, so the bins cover the middle of each axis
    colour = cv2.calcHist([np.clip(lab, 80, 175)], [1, 2], None, [COLOUR, COLOUR], [80, 176] * 2)
    light = cv2.GaussianBlur(light, (1, 3), 0).ravel()
    colour = cv2.GaussianBlur(colour, (3, 3), 0).ravel()
    return np.concatenate([light / light.sum(), colour / colour.sum()]).astype(np.float32) / 2
