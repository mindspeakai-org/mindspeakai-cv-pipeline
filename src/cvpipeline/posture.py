"""Whether each person is sitting, standing, walking or lying down, and since when.

Three parts:

- `classify` reads one pose: the angle of the torso, and where the knees and ankles are relative
  to the hips, measured in torso lengths so that size and distance don't matter. The leg rules
  come from the earlier T1 home-monitoring research, moved to MediaPipe's points; its failure
  cases (a duvet over the legs, legs hidden by furniture) shaped them. One rule is new: when the
  lower legs are hidden, for example by a table or cushion, hips resting inside a chair, sofa or
  bed found in the same frame count as sitting. Without it, someone on a sofa behind a coffee
  table is never seen sitting. HUMAN_INTELLIGENCE.md has the measurements.
- `Movement` measures how fast a person's feet move across the picture, in body heights a
  second, after taking away any movement of the camera itself. Walking is moving while upright.
- `PostureFilter` turns the per-frame guesses into a steady state. A new posture must be seen
  for HOLD seconds, on at least two poses, before it is believed; it then starts from when it was
  first seen, so durations aren't cut short by the wait. A short run of unclear poses keeps the
  current posture; only UNCLEAR_HOLD seconds of them make it unknown. So does any run while the
  person's box keeps the shape and place it had when the posture was last seen (`steady`): a
  body that hasn't changed shape hasn't changed posture, even once furniture hides its legs.

"unknown" is a real answer: it means the evidence wasn't enough, and its time is counted as
uncertain rather than given to any posture.
"""

from collections import deque
from math import hypot

import numpy as np

from .pose import Pose
from .scene import Detection

SITTING, STANDING, WALKING, LYING, UNKNOWN = "sitting", "standing", "walking", "lying", "unknown"
POSTURES = (SITTING, STANDING, WALKING, LYING, UNKNOWN)

# MediaPipe points: (shoulder, hip, knee, ankle) on the person's left, then right.
SIDES = ((11, 23, 25, 27), (12, 24, 26, 28))
SEATS = frozenset({"chair", "couch", "bed"})
UPRIGHT = 0.7  # cosine of the torso's angle from vertical, above which legs are read
FLAT = 0.5  # cosine under which the torso is lying flat
LONG_TORSO = 0.12  # of the box's longer side: a shorter torso is too foreshortened to measure
WIDE = 1.25  # a lying person's box is this much wider than tall, unless they lie on a bed

HOLD = 0.6  # seconds a new posture must last
HOLD_POSES = 2  # poses it must be seen in
UNCLEAR_HOLD = 3.0  # seconds of unclear poses before the posture becomes unknown
WALK_SPEED = 0.25  # body heights a second, to start walking
STILL_SPEED = 0.12  # and below which walking stops
MOVEMENT_WINDOW = 1.0  # seconds of positions that speed is measured over
STEADY_HEIGHT = 0.25  # change in box height, as a share, beyond which a body changed shape
STEADY_MOVE = 0.3  # movement of the box's bottom centre, in heights, beyond which it moved


def classify(pose: Pose | None, box: tuple, furniture: list[Detection] = ()) -> str:
    """One pose's posture: sitting, standing, lying or unknown. Walking needs movement too."""
    if pose is None:
        return UNKNOWN
    points = pose.points
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    sides = []
    for shoulder, hip, knee, ankle in SIDES:
        if not (pose.seen(shoulder) and pose.seen(hip)):
            continue
        (sx, sy), (hx, hy) = points[shoulder, :2], points[hip, :2]
        torso = hypot(hx - sx, hy - sy)
        if torso > 0 and torso >= LONG_TORSO * max(width, height):
            sides.append((hx, hy, torso, (hy - sy) / torso, knee, ankle))
    if not sides:
        return UNKNOWN
    flat = all(abs(vertical) <= FLAT for *_, vertical, _, _ in sides)
    hips = np.mean([(hx, hy) for hx, hy, *_ in sides], axis=0)
    if flat and (width > WIDE * height or _resting_on(hips, furniture, {"bed", "couch"}, 0.0)):
        return LYING

    sitting = standing = False
    shortened = raised = legs = 0
    for hx, hy, torso, vertical, knee, ankle in sides:
        # A leg counts only with its lower leg in view: a knee guessed under a blanket or behind
        # furniture, with no ankle seen below it, is no evidence of a seated thigh.
        if vertical < UPRIGHT or not (pose.seen(knee) and pose.seen(ankle)):
            continue
        (kx, ky), ankle_y = points[knee, :2], points[ankle, 1]
        shin = ankle_y - ky
        if shin <= 0:
            continue
        legs += 1
        thigh = hypot(kx - hx, ky - hy)
        if thigh < 0.25 * torso:
            shortened += shin >= 0.25 * torso  # a seated thigh pointing at the camera
            continue
        if ky < hy and shin >= 0.25 * torso and abs(ankle_y - hy) <= 0.25 * torso:
            raised += 1  # knees drawn up, feet at hip height
        sitting |= abs(ky - hy) <= 0.60 * thigh
        if ky - hy >= 0.60 * thigh and shin >= 0.25 * torso:
            # Facing the camera, seated thighs look shorter than both torso and shins.
            if ky - hy <= 0.70 * torso and ky - hy <= 0.85 * shin:
                shortened += 1
            else:
                standing = True
    sitting |= shortened == 2 or raised == 2
    if sitting != standing:
        return SITTING if sitting else STANDING
    if legs == 0 and all(vertical >= UPRIGHT for *_, vertical, _, _ in sides):
        return _hidden_legs(pose, sides, hips, furniture)
    return UNKNOWN


def _hidden_legs(pose: Pose, sides: list, hips: np.ndarray, furniture: list[Detection]) -> str:
    """Upright, with no lower leg in view: sitting if the hips rest in a seat, else unknown.

    Knees seen well below the hips mean someone standing behind the furniture instead.
    """
    torso = np.mean([side[2] for side in sides])
    for _, hy, _, _, knee, _ in sides:
        if pose.seen(knee) and pose.points[knee, 1] - hy > 0.6 * torso:
            return UNKNOWN
    return SITTING if _resting_on(hips, furniture, SEATS, 0.2) else UNKNOWN


def _resting_on(point: np.ndarray, furniture: list[Detection], kinds: set, top: float) -> bool:
    """Whether a point lies in a piece of furniture, below the `top` share of its box.

    Someone standing behind a sofa has their hips at or above its back, near the top of its box.
    """
    for item in furniture:
        if item.label not in kinds:
            continue
        x1, y1, x2, y2 = item.bbox
        if x1 <= point[0] <= x2 and y1 + top * (y2 - y1) <= point[1] <= y2:
            return True
    return False


class Movement:
    """How fast someone's feet move over the last MOVEMENT_WINDOW seconds, in heights a second."""

    def __init__(self):
        self._seen: deque[tuple[float, float, float, float]] = deque()  # time, x, y, height

    def add(self, time: float, box: tuple, camera: tuple[float, float] = (0.0, 0.0)) -> None:
        """`camera` is how far the whole picture has moved so far, to take away."""
        x1, y1, x2, y2 = box
        self._seen.append((time, (x1 + x2) / 2 - camera[0], y2 - camera[1], y2 - y1))
        while time - self._seen[0][0] > MOVEMENT_WINDOW:
            self._seen.popleft()

    def speed(self) -> float | None:
        """None until half a window of positions has been seen."""
        if len(self._seen) < 3 or self._seen[-1][0] - self._seen[0][0] < MOVEMENT_WINDOW / 2:
            return None
        start, end = self._seen[0], self._seen[-1]
        height = float(np.median([seen[3] for seen in self._seen]))
        distance = hypot(end[1] - start[1], end[2] - start[2])
        return distance / max(height, 1.0) / (end[0] - start[0])

    def clear(self) -> None:
        self._seen.clear()


def steady(anchor: tuple | None, box: tuple) -> bool:
    """Whether a box has kept the shape and place of `anchor`, where a posture was last seen.

    Standing up or sitting down changes a box's height by a third or more, even with the legs
    hidden; walking away moves it.
    """
    if anchor is None:
        return False
    height = max(anchor[3] - anchor[1], 1.0)
    if abs((box[3] - box[1]) / height - 1) > STEADY_HEIGHT:
        return False
    moved = hypot((box[0] + box[2] - anchor[0] - anchor[2]) / 2, box[3] - anchor[3])
    return moved <= STEADY_MOVE * height


def combine(posture: str, speed: float | None, walking: bool, box: tuple) -> str:
    """A pose's posture and the person's movement together. `walking` is the current state."""
    moving = speed is not None and speed >= (STILL_SPEED if walking else WALK_SPEED)
    upright = box[3] - box[1] > box[2] - box[0]
    if moving and (posture == STANDING or (posture == UNKNOWN and upright)):
        return WALKING
    return posture


class PostureFilter:
    """A person's steady posture, from per-frame guesses. Times are seconds."""

    def __init__(self, now: float, state: str = UNKNOWN):
        self.state = state
        self.since = now
        self._candidate: str | None = None
        self._candidate_since = now
        self._candidate_poses = 0
        self._unclear_since: float | None = None

    def update(self, now: float, guess: str, new_pose: bool, steady: bool = False) -> float | None:
        """Take one frame's guess. Returns when a new posture began, if it changed.

        `new_pose` says whether a pose was read for this frame, rather than the last one reused.
        `steady` says whether the body has kept its shape since the posture was last seen.
        """
        if guess == UNKNOWN:
            if self.state == UNKNOWN:
                self._candidate = None
                return None
            if steady:
                self._unclear_since = None
                return None
            if self._unclear_since is None:
                self._unclear_since = now
            if now - self._unclear_since >= UNCLEAR_HOLD:
                return self._switch(UNKNOWN, self._unclear_since)
            return None
        self._unclear_since = None
        if guess == self.state:
            self._candidate = None
            return None
        if guess != self._candidate:
            self._candidate, self._candidate_since, self._candidate_poses = guess, now, 0
        self._candidate_poses += new_pose
        if now - self._candidate_since >= HOLD and self._candidate_poses >= HOLD_POSES:
            return self._switch(guess, self._candidate_since)
        return None

    @property
    def settling(self) -> bool:
        """A different posture is being seen but isn't believed yet."""
        return self._candidate is not None or self._unclear_since is not None

    def _switch(self, state: str, since: float) -> float:
        self.state, self.since = state, max(since, self.since)
        self._candidate, self._unclear_since = None, None
        return self.since
