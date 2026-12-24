"""A second look for small things, right where a hand is or where something may be.

The detector sees the whole picture shrunk to 512 pixels a side, in which a bottle across the room
is a dozen pixels high. So a square of the frame as it came is cut out and looked at by itself,
several times larger: round a hand that does something, or round a thing the whole picture is
unsure of. What is found is placed back in the frame, and `objects` weighs it with what the whole
picture showed. It can only show what the camera caught: enlarging a blur shows a larger blur.

How wide a square matters more than how large it ends up. On labelled photos things were found
best in one of 2.5 to 4 times their size. In a tighter one they lose what is round them, and more
of them are called something else (OBJECT_RECOGNITION.md). What a hand has is unknown, so a look
that shows nothing is followed by one of another size, and one that cut something off by one
round that thing.

Only a detection counts, by the same detector: a hand's movement says where to look, never that
anything is there. What the square cuts off is left out, as half a thing is easily taken for
another. So is whatever isn't by the hand, unless the whole picture has something there too.

A look costs as much as the whole picture does. `interactions` decides when one is worth it.
"""

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .kinds import HANDHELD, KINDS, TRACKED
from .scene import Detection, SceneDetector, overlap, part_of

log = logging.getLogger(__name__)

# The sides of squares round a hand, in body scales (some 40 cm): for bags, keyboards and what is
# held with both hands; for bottles and books; for phones, mice and cups
SIZES = (3.6, 2.2, 1.3)
AROUND = 3.5  # and round a thing, in its own sizes
LEAST = 64  # pixels: a smaller one is only blur
WIDER = 1.5  # times as wide as the square: otherwise the whole picture shows nearly as much
ENOUGH_CLOSER = 0.75  # of the largest worthwhile square: those within it are tried first
ROOM = 1.8  # times a thing's size that a square must be, or it cuts into it
AHEAD = 0.25  # body scales from the hand on along the forearm, where what it has is
BY_HAND = 0.6  # body scales from the hand to what it may have to do with
SAME_THING = 0.5  # IoU with something the whole picture has, to be another view of that
ABOUT = 0.7  # share of what a look is about inside something it cut off, for that to be it
WEAK = 0.25  # confidence from which it says anything
# How much the brightness changes from one pixel to the next in a small copy of the square. Under
# this there is nothing to be seen in it, as in the dark or in a smear. Of 478 looks at stock clips
# 3 were; one in four still found something at two or three times as much
BLURRED = 4.0
# From near by, a fist, a brush or a phone is called a remote, and none ever was one (PHASE_9D.md)
NOT_ALONE = frozenset({"remote"})


@dataclass(frozen=True)
class HandAt:
    """A hand in this very frame."""

    side: str
    point: np.ndarray  # its middle, in pixels
    scale: float  # of its body
    along: np.ndarray | None = None  # which way the forearm points, if the elbow is seen


@dataclass(frozen=True)
class Look:
    """One closer look, and what came of it."""

    place: tuple[int, int, int, int]  # the square, in the frame's pixels
    why: str  # "hand", "candidate" or "asked"
    hands: tuple[str, ...] = ()  # which hands are in it
    track_id: int | None = None  # and whose
    found: list[Detection] = field(default_factory=list)  # in the frame's pixels
    left_out: list[tuple[Detection, str]] = field(default_factory=list)  # and why
    cut: tuple | None = None  # the box of what it was about, if the square cut that off
    took: float = 0.0  # milliseconds


class CloserLook:
    def __init__(self, detector: SceneDetector):
        self._detector = detector
        self.problem: str | None = None  # why it no longer looks

    def by_hand(
        self, image: np.ndarray, hands: list[HandAt], turn: int = 0, known: list[tuple] = ()
    ) -> Look | None:
        """A look round one hand, or round two in one. `turn` counts the looks that showed
        nothing: each time it is a square of another size. None if there is no point in it."""
        sides = sizes(image.shape, max(hand.scale for hand in hands))
        if not sides:
            return None
        side = sides[turn % len(sides)]
        points = [
            hand.point if hand.along is None else hand.point + AHEAD * hand.scale * hand.along
            for hand in hands
        ]
        spread = np.ptp(points, axis=0).max()
        side = int(min(max(side, spread + 2 * BY_HAND * hands[0].scale), max(sides)))
        return self._look(image, _square(image.shape, np.mean(points, axis=0), side), hands, known)

    @staticmethod
    def shows_more(shape: tuple, box: tuple) -> bool:
        """Whether a look at something could show more of it than the whole picture does."""
        return ROOM * max(box[2] - box[0], box[3] - box[1]) <= _longest(shape)

    def at(
        self, image: np.ndarray, box: tuple, hands: list[HandAt] = (), known: list[tuple] = ()
    ) -> Look | None:
        """A look round something that was seen. None if the whole picture shows it as well."""
        if not self.shows_more(image.shape, box):
            return None
        size = max(box[2] - box[0], box[3] - box[1])
        side = int(min(max(AROUND * size, LEAST), _longest(image.shape)))
        middle = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        place = _square(image.shape, middle, side)
        return self._look(image, place, hands, [*known, box], box)

    def _look(self, image, place: tuple, hands, known, about=None) -> Look | None:
        x1, y1, x2, y2 = place
        part = image[y1:y2, x1:x2]
        if self.problem is not None or blurred(part):
            return None
        began = time.perf_counter()
        try:
            seen = self._detector.detect(part, weak_objects=WEAK)
        except Exception as error:  # everything else goes on without it
            log.exception("The closer look failed; going on without it")
            self.problem = str(error) or type(error).__name__
            return None
        found, left_out, cut = back(seen, place, image.shape, hands, known, about)
        inside = tuple(h.side for h in hands if x1 <= h.point[0] <= x2 and y1 <= h.point[1] <= y2)
        took = 1000 * (time.perf_counter() - began)
        return Look(place, "hand", inside, None, found, left_out, cut, took)


def _longest(shape: tuple) -> float:
    """The largest square that still shows more than the whole picture does."""
    return min(shape[0], shape[1] / WIDER)


def sizes(shape: tuple, scale: float) -> list[int]:
    """The sides of the squares to try round a hand, in pixels, in the order to try them. Of those
    that are much closer than the whole picture the largest comes first: it cuts the least off."""
    most = _longest(shape)
    if SIZES[0] * scale < LEAST:
        return []
    sides = sorted({int(min(size * scale, most)) for size in SIZES if size * scale >= LEAST})
    near = [side for side in sides if side <= ENOUGH_CLOSER * most]
    return near[::-1] + sides[len(near) :]


def _square(shape: tuple, middle: np.ndarray, side: int) -> tuple[int, int, int, int]:
    """A square round a point, moved to lie inside the picture."""
    height, width = shape[:2]
    left = int(np.clip(middle[0] - side / 2, 0, width - side))
    top = int(np.clip(middle[1] - side / 2, 0, height - side))
    return left, top, left + side, top + side


def blurred(part: np.ndarray) -> bool:
    small = cv2.resize(part, (96, 96), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_32F).std()) < BLURRED


def back(
    seen: list[Detection],
    place: tuple,
    shape: tuple,
    hands: list[HandAt],
    known: list[tuple],
    about: tuple | None = None,
) -> tuple[list[Detection], list[tuple[Detection, str]], tuple | None]:
    """What was seen in a square, where it is in the picture: what counts, what doesn't and why,
    and the surest thing that the square cut off of those it was for: what `about` is part of, or
    without that whatever is by a hand."""
    height, width = shape[:2]
    left, top, right, bottom = place
    found, left_out, cut_off = [], [], None
    for thing in seen:
        name = TRACKED.get(thing.label)
        if name is None:
            continue
        x1, y1, x2, y2 = thing.bbox
        x1, y1, x2, y2 = box = (x1 + left, y1 + top, x2 + left, y2 + top)
        thing = Detection(thing.class_id, thing.label, box, thing.confidence)
        cut = (
            (x1 <= left + 1 and left > 0)
            or (y1 <= top + 1 and top > 0)
            or (x2 >= right - 1 and right < width)
            or (y2 >= bottom - 1 and bottom < height)
        )
        by_hand = any(_apart(box, hand.point) <= BY_HAND * hand.scale for hand in hands)
        if cut:
            left_out.append((thing, "Cut off by the edge of the crop"))
            meant = by_hand if about is None else part_of(about, box) >= ABOUT
            if meant and cut_off is None and KINDS[name].portable:
                cut_off = box
        elif any(overlap(box, other) >= SAME_THING for other in known):
            found.append(thing)
        elif name not in HANDHELD:
            left_out.append((thing, "Too large to be judged from a crop"))
        elif not by_hand:
            left_out.append((thing, "Not by the hand"))
        elif name in NOT_ALONE:
            left_out.append((thing, "Only in the crop, where a fist looks like one"))
        else:
            found.append(thing)
    return found, left_out, cut_off


def _apart(box: tuple, point: np.ndarray) -> float:
    """From a point to the nearest edge of a box, in pixels; 0 inside it."""
    dx = max(box[0] - point[0], 0.0, point[0] - box[2])
    dy = max(box[1] - point[1], 0.0, point[1] - box[3])
    return float(np.hypot(dx, dy))
