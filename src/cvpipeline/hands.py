"""The fingers of one person's hand, read only when they matter, from MediaPipe's Hand Landmarker.

The body pose gives a wrist and three rough points of each hand, for nothing extra. Whether
fingers are wrapped round a bottle needs the hand model, which costs about as much as a pose, so
`interactions` asks for it only for a hand near something, and only now and then.

The model is given a square round one wrist, never the whole picture. A hand it finds there is
accepted only if it is joined to that wrist: near it, for the size of the body, and clearly nearer
to it than to any other wrist in view, whether the same person's other one or somebody else's.
Otherwise there is no hand. Not finding one says nothing: hands are small, blurred and hidden.
"""

import logging
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from . import gles
from .models import ensure_model
from .network import keep_local

log = logging.getLogger(__name__)

LEFT, RIGHT = "left", "right"  # the person's own
SIDES = (LEFT, RIGHT)

WRIST, THUMB_TIP, INDEX_TIP = 0, 4, 8
TIPS, KNUCKLES = (8, 12, 16, 20), (5, 9, 13, 17)  # index to little finger
CROP = 1.8  # the square's side, in body scales (about a shoulder width)
LEAST_CROP = 72  # pixels: in a smaller one the hand is under about 25 pixels, and unreadable
JOINED = 0.45  # body scales from the pose's wrist to the hand's
CLEARER = 1.5  # times nearer to its own wrist than to any other
# How far the fingertips are from the wrist, over how far the knuckles are
OPEN, CLOSED = 1.65, 1.2


@dataclass(frozen=True)
class Hand:
    points: np.ndarray  # (21, 2): x and y in frame pixels, in MediaPipe's order
    time: float  # seconds, on the clock of the caller

    @property
    def palm(self) -> np.ndarray:
        return self.points[[WRIST, *KNUCKLES]].mean(axis=0)

    @property
    def size(self) -> float:
        """From the wrist to the middle knuckle, in pixels."""
        return float(np.hypot(*(self.points[9] - self.points[WRIST])))

    @property
    def openness(self) -> float:
        """About 1 for a fist and 2 for a flat hand; less when fingers point at the camera."""
        tips = np.hypot(*(self.points[list(TIPS)] - self.points[WRIST]).T)
        knuckles = np.hypot(*(self.points[list(KNUCKLES)] - self.points[WRIST]).T)
        return float((tips / np.maximum(knuckles, 1e-6)).mean())

    @property
    def grasp(self) -> str:
        """How the fingers are held, roughly: "open", "curled" (as round a bottle) or "closed"."""
        openness = self.openness
        return "open" if openness >= OPEN else "closed" if openness <= CLOSED else "curled"

    @property
    def direction(self) -> float:
        """Where the hand points, in degrees: 0 to the picture's right, 90 up."""
        x, y = self.points[9] - self.points[WRIST]
        return float(np.degrees(np.arctan2(-y, x)))

    def tips_in(self, box: tuple, margin: float) -> int:
        """How many fingertips, thumb included, are in a box or within `margin` pixels of it."""
        x1, y1, x2, y2 = box
        tips = self.points[[THUMB_TIP, *TIPS]]
        inside = (
            (tips[:, 0] >= x1 - margin)
            & (tips[:, 0] <= x2 + margin)
            & (tips[:, 1] >= y1 - margin)
            & (tips[:, 1] <= y2 + margin)
        )
        return int(inside.sum())


def landmarker() -> vision.HandLandmarker:
    gles.ensure()
    keep_local()
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model("hand"))),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )
    )


class HandReader:
    """One model for everyone's hands: it looks afresh each time. It is loaded when a hand is
    first near something. If it can't be, `problem` says why and no hand is ever found.

    Not safe to share between threads.
    """

    def __init__(self, create=landmarker):
        self._create = create
        self._found = None
        self.problem: str | None = None

    @property
    def loaded(self) -> bool:
        return self._found is not None

    def read(
        self,
        bgr: np.ndarray,
        wrist: np.ndarray,
        scale: float,
        time: float,
        others: list[np.ndarray] = (),
    ) -> Hand | None:
        """The hand at `wrist`, or None. `scale` is the size of the body, about a shoulder width,
        and `others` are all the other wrists in view: the same person's, and everyone else's."""
        side = CROP * scale
        if side < LEAST_CROP:
            return None
        height, width = bgr.shape[:2]
        left, top = max(0, int(wrist[0] - side / 2)), max(0, int(wrist[1] - side / 2))
        right, bottom = min(width, int(wrist[0] + side / 2)), min(height, int(wrist[1] + side / 2))
        if right - left < LEAST_CROP / 2 or bottom - top < LEAST_CROP / 2:
            return None  # hardly in the picture
        if self._found is None:
            if self.problem is not None:
                return None
            try:
                self._found = self._create()
            except Exception as error:  # a missing model or library: actions do without fingers
                log.exception("Could not load the hand reader; going on without it")
                self.problem = str(error) or type(error).__name__
                return None
        crop = np.ascontiguousarray(cv2.cvtColor(bgr[top:bottom, left:right], cv2.COLOR_BGR2RGB))
        result = self._found.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        hands = [
            np.array([[left + p.x * (right - left), top + p.y * (bottom - top)] for p in hand])
            for hand in result.hand_landmarks
        ]
        points = owned(hands, wrist, scale, others)
        return None if points is None else Hand(points, time)

    def close(self) -> None:
        if self._found is not None:
            self._found.close()
            self._found = None


def owned(
    hands: list[np.ndarray], wrist: np.ndarray, scale: float, others: list[np.ndarray] = ()
) -> np.ndarray | None:
    """Of the hands found, the one that is joined to `wrist` and to no other, if any."""
    mine = []
    for points in hands:
        away = float(np.hypot(*(points[WRIST] - wrist)))
        nearest = min((float(np.hypot(*(points[WRIST] - o))) for o in others), default=np.inf)
        if away <= JOINED * scale and away * CLEARER <= nearest:
            mine.append((away, points))
    return min(mine, key=lambda pair: pair[0])[1] if mine else None
