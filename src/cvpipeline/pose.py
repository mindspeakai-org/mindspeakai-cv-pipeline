"""Body points for each followed person, from MediaPipe's Pose Landmarker run on their box.

The detector has already found everyone, so the pose model only looks at one person's box at a
time, made a little larger. Each person gets their own landmarker in video mode, which follows
the body from one call to the next instead of searching the picture again: about 2.5 times
faster on this project's laptop than looking afresh each time (see HUMAN_INTELLIGENCE.md).

MediaPipe looks for an upright body, so someone lying across the picture often gives no pose,
or one without a torso. For a box wider than tall (TURN_WIDE), when that happens, the box is
also read turned a quarter each way, by one shared landmarker that looks afresh each time (it
can't follow a body that turns between calls), and the pose with the most of its torso seen is
kept.

Points come back in the frame's pixels, with MediaPipe's 33-point layout (as in `landmarks`) and
its visibility from 0 to 1. A pose that doesn't sit on the person's own box, for example because
someone else fills most of it, is thrown away rather than given to the wrong person.
"""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from . import gles
from .models import ensure_model
from .network import keep_local

MARGIN = 0.15  # of the box's size, added on each side so hands and feet aren't cut off
MIN_HEIGHT = 48  # pixels; a smaller person gives no usable points
MAX_PEOPLE = 4  # landmarkers kept at once; each holds about 55 MB
VISIBLE = 0.5  # visibility from which a point counts as seen
SHOULDERS, HIPS = (11, 12), (23, 24)
TORSO = SHOULDERS + HIPS
OWN_BOX = 0.6  # share of the seen points that must lie in the person's own (enlarged) box
TURN_WIDE = 1.2  # a box this much wider than tall is also read turned, if need be; 0: never


@dataclass(frozen=True)
class Pose:
    points: np.ndarray  # (33, 3): x and y in frame pixels, visibility
    time: float  # seconds, on the clock of the caller

    def seen(self, index: int) -> bool:
        return bool(self.points[index, 2] >= VISIBLE)


def landmarker(mode=vision.RunningMode.VIDEO) -> vision.PoseLandmarker:
    gles.ensure()  # raises gles.MissingLibrary, saying what to do, where MediaPipe can't run
    keep_local()
    return vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model("pose"))),
            running_mode=mode,
            num_poses=1,
        )
    )


def still_landmarker() -> vision.PoseLandmarker:
    return landmarker(vision.RunningMode.IMAGE)


class PoseEstimator:
    """Landmarkers for the people being followed, at most MAX_PEOPLE at once.

    Not safe to share between threads.
    """

    def __init__(self, create=landmarker, warm: int = 0, still=still_landmarker):
        gles.ensure()  # MediaPipe's pictures need its library too, whoever reads them
        self._create = create
        self._still, self._turner = still, None  # for turned boxes, made when first needed
        self._busy: dict[int, object] = {}  # person key -> landmarker
        self._idle: list = [create() for _ in range(warm)]
        self._last_ms: dict[int, int] = {}  # landmarker id -> its last timestamp

    def estimate(
        self,
        bgr: np.ndarray,
        key: int,
        box: tuple[float, float, float, float],
        time_ms: int,
        others: list[tuple[float, float, float, float]] = (),
    ) -> Pose | None:
        """The pose of the person in `box`, or None if it can't be seen well enough.

        `key` names the person across calls. `others` are other people's boxes, so that a pose
        lying on one of them isn't taken for this person's.
        """
        height, width = bgr.shape[:2]
        x1, y1, x2, y2 = box
        if y2 - y1 < MIN_HEIGHT:
            return None
        found = self._landmarker(key)
        if found is None:
            return None
        margin_x, margin_y = MARGIN * (x2 - x1), MARGIN * (y2 - y1)
        left, top = max(0, int(x1 - margin_x)), max(0, int(y1 - margin_y))
        right, bottom = min(width, int(x2 + margin_x) + 1), min(height, int(y2 + margin_y) + 1)
        if right - left < 8 or bottom - top < 8:
            return None
        crop = cv2.cvtColor(bgr[top:bottom, left:right], cv2.COLOR_BGR2RGB)
        result = found.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)),
            self._timestamp(found, time_ms),
        )
        points = None
        if result.pose_landmarks:
            points = _points(result.pose_landmarks[0])
            points[:, 0] = left + points[:, 0] * (right - left)
            points[:, 1] = top + points[:, 1] * (bottom - top)
            if not belongs(points, box, others):
                self._reset(key)
                points = None
        if TURN_WIDE and x2 - x1 >= TURN_WIDE * (y2 - y1) and _torso(points) < 2:
            turned = self._turned(crop, (left, top), box, others)
            if turned is not None and _torso(turned) > _torso(points):
                points = turned
        return None if points is None else Pose(points, time_ms / 1000)

    def _turned(self, crop: np.ndarray, corner: tuple, box, others) -> np.ndarray | None:
        """The crop read turned a quarter each way: the pose with the most torso seen."""
        if self._turner is None:
            self._turner = self._still()
        height, width = crop.shape[:2]
        best = None
        for turn in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            image = np.ascontiguousarray(cv2.rotate(crop, turn))
            result = self._turner.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
            if not result.pose_landmarks:
                continue
            points = _points(result.pose_landmarks[0])
            u, v = points[:, 0] * height, points[:, 1] * width  # in the turned picture
            if turn == cv2.ROTATE_90_CLOCKWISE:  # (x, y) went to (height - y, x)
                points[:, 0], points[:, 1] = v, height - u
            else:  # (x, y) went to (y, width - x)
                points[:, 0], points[:, 1] = width - v, u
            points[:, 0] += corner[0]
            points[:, 1] += corner[1]
            if belongs(points, box, others) and _torso(points) > _torso(best):
                best = points
        return best

    def release(self, key: int) -> None:
        """The person has gone: forget how they looked and free their landmarker."""
        found = self._busy.pop(key, None)
        if found is not None:
            self._forget(found)
            self._idle.append(found)

    def close(self) -> None:
        for found in [*self._busy.values(), *self._idle, *filter(None, [self._turner])]:
            found.close()
        self._turner = None
        self._busy.clear()
        self._idle.clear()

    def _landmarker(self, key: int):
        if key in self._busy:
            return self._busy[key]
        if self._idle:
            self._busy[key] = self._idle.pop()
        elif len(self._busy) < MAX_PEOPLE:
            self._busy[key] = self._create()
        else:
            return None
        return self._busy[key]

    def _reset(self, key: int) -> None:
        """Make the person's landmarker look afresh next time, instead of following a body."""
        found = self._busy.get(key)
        if found is not None:
            self._forget(found)

    def _forget(self, found) -> None:
        # A picture with nobody in it ends the landmarker's following, so the next person it is
        # given starts clean instead of from someone else's last pose.
        blank = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((32, 32, 3), np.uint8))
        found.detect_for_video(blank, self._timestamp(found, self._last_ms.get(id(found), 0) + 1))

    def _timestamp(self, found, time_ms: int) -> int:
        """Each landmarker needs times that only go up, whoever it was last used for."""
        stamp = max(int(time_ms), self._last_ms.get(id(found), -1) + 1)
        self._last_ms[id(found)] = stamp
        return stamp


def _points(landmarks) -> np.ndarray:
    return np.array([[p.x, p.y, p.visibility] for p in landmarks], float)


def _torso(points: np.ndarray | None) -> int:
    """How many of the torso's four points are seen."""
    return 0 if points is None else int((points[list(TORSO), 2] >= VISIBLE).sum())


def belongs(
    points: np.ndarray,
    box: tuple[float, float, float, float],
    others: list[tuple[float, float, float, float]] = (),
) -> bool:
    """Whether a pose lies on the person in `box` rather than on someone else.

    Its torso must be in the box, more of its seen points must be in the (enlarged) box than
    not, and no other person's box may hold the torso more centrally.
    """
    seen = points[points[:, 2] >= VISIBLE]
    if len(seen) < 4:
        return False
    torso = points[list(TORSO)]
    torso = torso[torso[:, 2] >= VISIBLE]
    centre = (torso if len(torso) else seen)[:, :2].mean(axis=0)
    if not _contains(box, centre):
        return False
    if np.mean([_contains(_enlarge(box), p) for p in seen[:, :2]]) < OWN_BOX:
        return False
    own = _off_centre(box, centre)
    return not any(
        _contains(other, centre) and _off_centre(other, centre) < own for other in others
    )


def _contains(box, point) -> bool:
    return bool(box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])


def _enlarge(box):
    margin_x, margin_y = MARGIN * (box[2] - box[0]), MARGIN * (box[3] - box[1])
    return (box[0] - margin_x, box[1] - margin_y, box[2] + margin_x, box[3] + margin_y)


def _off_centre(box, point) -> float:
    """How far a point is from a box's centre, in halves of the box's width and height."""
    width, height = max(box[2] - box[0], 1), max(box[3] - box[1], 1)
    dx = (point[0] - (box[0] + box[2]) / 2) / (width / 2)
    dy = (point[1] - (box[1] + box[3]) / 2) / (height / 2)
    return float(np.hypot(dx, dy))
