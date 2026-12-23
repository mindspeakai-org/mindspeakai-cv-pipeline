"""A second look for small things, right where a hand is.

The detector sees the whole picture shrunk to 512 pixels a side, in which a bottle across the room
is a dozen pixels high. So when a hand does something, the square round it is cut out of the frame
as it came and looked at by itself, several times larger. What is found is placed back in the
frame and joins what the detector saw there. `objects` then merges what is the same and follows it.

Only a detection counts, by the same detector and the same limits: a hand's movement says where to
look, never that anything is there. What the square cuts off is left out, as half a thing is easily
taken for another. So is whatever isn't by the hand, or isn't small: the whole picture shows that
better, and an open book from near by was taken for a laptop.

A look costs as much as the whole picture does, so `interactions` asks for few: one at a time, for a
hand that has nothing known in it, and ever fewer while they show nothing new.
"""

import logging

import numpy as np

from .objects import CONTAINERS
from .scene import TRACKED, Detection, SceneDetector

log = logging.getLogger(__name__)

# No remotes: from near by, a fist, a brush or a phone is called one, and none ever was
SMALL = CONTAINERS | {"phone", "book"}
# Its side, in body scales. Less cuts off most books; with more, small things are small again, and
# more is taken for something else (PHASE_9D.md)
SQUARE = 3.6
LEAST = 64  # pixels: a smaller one is only blur
WIDER = 1.5  # times as wide as the square: otherwise the whole picture shows nearly as much
BY_HAND = 0.6  # body scales from the hand to what it may have to do with
WEAK = 0.25  # confidence from which something already followed is still seen


class CloserLook:
    def __init__(self, detector: SceneDetector):
        self._detector = detector
        self.problem: str | None = None  # why it no longer looks

    def look(self, image: np.ndarray, hand: np.ndarray, scale: float) -> list[Detection] | None:
        """The small things by a hand, in the frame's own pixels. None if it didn't look."""
        place = square(image.shape, hand, scale)
        if place is None or self.problem is not None:
            return None
        x1, y1, x2, y2 = place
        try:
            seen = self._detector.detect(image[y1:y2, x1:x2], weak_objects=WEAK)
        except Exception as error:  # everything else goes on without it
            log.exception("The closer look failed; going on without it")
            self.problem = str(error) or type(error).__name__
            return None
        return back(seen, place, image.shape, hand, scale)


def square(shape: tuple, hand: np.ndarray, scale: float) -> tuple[int, int, int, int] | None:
    """The part of the picture round a hand, moved to lie inside it. None if a look at that would
    show nothing more."""
    height, width = shape[:2]
    side = int(min(SQUARE * scale, height, width))
    if side < LEAST or width < WIDER * side:
        return None
    left = int(np.clip(hand[0] - side / 2, 0, width - side))
    top = int(np.clip(hand[1] - side / 2, 0, height - side))
    return left, top, left + side, top + side


def back(
    seen: list[Detection], place: tuple, shape: tuple, hand: np.ndarray, scale: float
) -> list[Detection]:
    """What was seen in a square, where it is in the picture: small things by the hand, whole."""
    height, width = shape[:2]
    left, top, right, bottom = place
    found = []
    for thing in seen:
        if TRACKED.get(thing.label) not in SMALL:
            continue
        x1, y1, x2, y2 = thing.bbox
        x1, y1, x2, y2 = x1 + left, y1 + top, x2 + left, y2 + top
        cut = (
            (x1 <= left + 1 and left > 0)
            or (y1 <= top + 1 and top > 0)
            or (x2 >= right - 1 and right < width)
            or (y2 >= bottom - 1 and bottom < height)
        )
        far = np.hypot(max(x1 - hand[0], 0.0, hand[0] - x2), max(y1 - hand[1], 0.0, hand[1] - y2))
        if not cut and far <= BY_HAND * scale:
            found.append(Detection(thing.class_id, thing.label, (x1, y1, x2, y2), thing.confidence))
    return found
