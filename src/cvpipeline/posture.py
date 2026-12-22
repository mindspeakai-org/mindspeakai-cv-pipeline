"""Whether each person is sitting, standing, walking, bending or lying down, and since when.

Three parts:

- `classify` reads one pose: the angle of the torso, and where the knees and ankles are relative
  to the hips, measured in torso lengths so that size and distance don't matter. The leg rules
  come from the earlier T1 home-monitoring research, moved to MediaPipe's points; its failure
  cases (a duvet over the legs, legs hidden by furniture) shaped them. One rule is new: when the
  lower legs are hidden, for example by a table or cushion, hips resting inside a chair, sofa or
  bed found in the same frame count as sitting. Without it, someone on a sofa behind a coffee
  table is never seen sitting. HUMAN_INTELLIGENCE.md has the measurements. Phase 9A added the
  tilted torso: straight legs below it are bending; level thighs with shins down are sitting
  forward, as at a table. No footage we have labels bending, so that rule is checked only on
  drawn poses and by eye (PHASE_9A.md).
- `Movement` measures how fast a person moves, in body heights a second, after taking away any
  movement of the camera itself: the faster of their feet, and their sideways movement plus their
  approach (the box growing or shrinking in both width and height). Indoors, people walk slowly
  and often towards or away from the camera. Sideways movement is how far both sides of the box
  moved the same way: standing up from a chair seen side on moves only the side at the knees.
  Nor does it change width and height together, so it is no approach. Walking is moving while
  upright.
- `PostureFilter` turns the per-frame guesses into a steady state. A new posture must be seen
  for HOLD seconds, on at least two poses, before it is believed; it then starts from when it was
  first seen, so durations aren't cut short by the wait. Standing and walking are both upright:
  someone moving at about walking pace is seen as one, then the other, and time upright counts
  towards whichever is seen last rather than starting the wait again. A short run of unclear
  poses keeps the current posture; only UNCLEAR_HOLD seconds of them make it unknown. So does
  any run while the person's box keeps the shape and place it had when the posture was last
  seen (`steady`): a body that hasn't changed shape hasn't changed posture, even once furniture
  hides its legs.

"unknown" is a real answer: it means the evidence wasn't enough, and its time is counted as
uncertain rather than given to any posture.
"""

from collections import deque
from dataclasses import dataclass
from math import hypot

import numpy as np

from .pose import Pose
from .scene import Detection

SITTING, STANDING, WALKING, LYING = "sitting", "standing", "walking", "lying"
BENDING, UNKNOWN = "bending", "unknown"
POSTURES = (SITTING, STANDING, WALKING, BENDING, LYING, UNKNOWN)
UPRIGHT_POSTURES = {STANDING, WALKING}

# MediaPipe points: (shoulder, hip, knee, ankle) on the person's left, then right.
SIDES = ((11, 23, 25, 27), (12, 24, 26, 28))
SEATS = frozenset({"chair", "couch", "bed"})
UPRIGHT = 0.7  # cosine of the torso's angle from vertical, above which legs are read
FLAT_TORSO = 0.5  # cosine under which the torso is lying flat
LONG_TORSO = 0.12  # of the box's longer side: a shorter torso is too foreshortened to measure
WIDE = 1.25  # a lying person's box is this much wider than tall, unless they lie on a bed
# A tilted torso's legs: each part at least this long, in torso lengths, to be read at all (legs
# pointing at the camera say nothing), and pointing down this much (cosine from vertical)
LEG_PART = 0.5
DOWN = 0.8
LEVEL = 0.4  # knee within this share of the thigh from the hip's height: a seated thigh
# Sat down with the legs hidden: the head this share of the standing height lower than where
# the person last stood, about where they stood, and not merely further away
SAT_DROP = 0.3
SAT_SHIFT = 0.5  # sideways, in standing heights
SAT_WIDTH = 0.7  # the box at least this share of its standing width

HOLD = 0.6  # seconds a new posture must last
HOLD_POSES = 2  # poses it must be seen in
UNCLEAR_HOLD = 3.0  # seconds of unclear poses before the posture becomes unknown
# Body heights a second, to start walking, and below which walking stops. Chosen on development
# footage (PHASE_9A_1.md): people labelled walking move a median 0.2 heights a second, and 0.12
# tells walking from standing best (Phase 9A's 0.2 missed half of all walking).
WALK_SPEED = 0.12
STILL_SPEED = 0.08
MOVEMENT_WINDOW = 1.0  # seconds of positions that speed is measured over
STEADY_HEIGHT = 0.25  # change in box height, as a share, beyond which a body changed shape
STEADY_MOVE = 0.3  # movement of the box's bottom centre, in heights, beyond which it moved


# Why a reading is what it is. For unknown, what was missing.
NO_POSE = "no_pose"  # no body points could be read
TORSO_HIDDEN = "torso_hidden"  # no shoulder with its hip in view
TORSO_SHORT = "torso_short"  # the torso points at the camera, so its angle can't be measured
TORSO_TILTED = "torso_tilted"  # neither upright nor flat, and the legs don't say why
LEGS_HIDDEN = "legs_hidden"  # upright, with no lower leg in view and no seat beneath
LEGS_UNCLEAR = "legs_unclear"  # the legs seen fit no posture, or two at once
LEGS = "legs"  # read from the thighs and shins
TILTED = "tilted"  # a tilted torso over straight legs (bending), or over a seated lap
SEAT = "seat"  # upright, legs hidden, hips resting in a chair, sofa or bed
LOWERED = "lowered"  # upright, legs hidden, the head well below where this person last stood
FLAT = "flat"  # the torso lies flat on a bed or sofa, or the body is wider than tall
LEARNED = "learned"  # the rules couldn't tell; a model trained on labelled poses could
REASONS = (NO_POSE, TORSO_HIDDEN, TORSO_SHORT, TORSO_TILTED, LEGS_HIDDEN, LEGS_UNCLEAR)


@dataclass(frozen=True)
class Reading:
    """One pose's posture, why, and how much it rests on: the visibility (0 to 1) of the points
    the rule used. Evidence is not a calibrated probability."""

    posture: str
    reason: str
    evidence: float = 0.0


def classify(pose: Pose | None, box: tuple, furniture: list[Detection] = ()) -> str:
    """One pose's posture: sitting, standing, lying or unknown. Walking needs movement too."""
    return read(pose, box, furniture).posture


def read(
    pose: Pose | None, box: tuple, furniture: list[Detection] = (), stood: tuple | None = None
) -> Reading:
    """One pose's posture with its reason and evidence. See `classify`.

    `stood` is the box where this person was last seen standing, if known: with the legs
    hidden, a head well below it, in the same place, means they sat down (at a table, say).
    """
    if pose is None:
        return Reading(UNKNOWN, NO_POSE)
    points = pose.points
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    sides, torsos = [], 0
    for shoulder, hip, knee, ankle in SIDES:
        if not (pose.seen(shoulder) and pose.seen(hip)):
            continue
        (sx, sy), (hx, hy) = points[shoulder, :2], points[hip, :2]
        torso = hypot(hx - sx, hy - sy)
        torsos += 1
        if torso > 0 and torso >= LONG_TORSO * max(width, height):
            sides.append((hx, hy, torso, (hy - sy) / torso, knee, ankle))
    if not sides:
        return Reading(UNKNOWN, TORSO_SHORT if torsos else TORSO_HIDDEN)
    trunk = _visibility(pose, [i for side in SIDES for i in side[:2]])
    if all(vertical < UPRIGHT for *_, vertical, _, _ in sides):
        tilted = _tilted(pose, sides)
        if tilted is not None:
            return tilted
    flat = all(abs(vertical) <= FLAT_TORSO for *_, vertical, _, _ in sides)
    hips = np.mean([(hx, hy) for hx, hy, *_ in sides], axis=0)
    if flat and (width > WIDE * height or _resting_on(hips, furniture, {"bed", "couch"}, 0.0)):
        return Reading(LYING, FLAT, trunk)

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
    upright = all(vertical >= UPRIGHT for *_, vertical, _, _ in sides)
    if sitting != standing:
        used = [i for side in SIDES for i in side if pose.seen(i)]
        return Reading(SITTING if sitting else STANDING, LEGS, _visibility(pose, used))
    if legs == 0 and upright:
        return _hidden_legs(pose, sides, hips, furniture, trunk, box, stood)
    return Reading(UNKNOWN, LEGS_UNCLEAR if upright else TORSO_TILTED)


def _tilted(pose: Pose, sides: list) -> Reading | None:
    """A torso leaning over: bending if every leg seen is straight and points down, sitting
    forward if every leg seen has a level thigh and a shin pointing down. Legs lying along the
    floor point neither way, so lying is left to the other rules."""
    points = pose.points
    bent = seated = False
    used = []
    for hx, hy, torso, vertical, knee, ankle in sides:
        if not (pose.seen(knee) and pose.seen(ankle)):
            continue
        (kx, ky), (ax, ay) = points[knee, :2], points[ankle, :2]
        thigh, shin = hypot(kx - hx, ky - hy), hypot(ax - kx, ay - ky)
        if shin < LEG_PART * torso or (ay - ky) / shin < DOWN:
            continue
        if thigh >= LEG_PART * torso and (ky - hy) / thigh >= DOWN:
            bent = True
        elif abs(ky - hy) <= LEVEL * thigh and vertical >= FLAT_TORSO:
            seated = True
        else:
            return None
        used += [knee, ankle]
    if bent == seated:
        return None
    used += [i for side in SIDES for i in side[:2]]
    return Reading(BENDING if bent else SITTING, TILTED, _visibility(pose, used))


def _hidden_legs(
    pose: Pose,
    sides: list,
    hips: np.ndarray,
    furniture: list[Detection],
    trunk: float,
    box: tuple,
    stood: tuple | None,
) -> Reading:
    """Upright, with no lower leg in view: sitting if the hips rest in a seat, or if the head is
    well below where this person last stood, there; else unknown.

    Knees seen well below the hips mean someone standing behind the furniture instead.
    """
    torso = np.mean([side[2] for side in sides])
    for _, hy, _, _, knee, _ in sides:
        if pose.seen(knee) and pose.points[knee, 1] - hy > 0.6 * torso:
            return Reading(UNKNOWN, LEGS_HIDDEN)
    if _resting_on(hips, furniture, SEATS, 0.2):
        return Reading(SITTING, SEAT, 0.6 * trunk)  # furniture is context, not a body seen
    if stood is not None and lowered(box, stood):
        return Reading(SITTING, LOWERED, 0.6 * trunk)  # as for a seat: the legs aren't seen
    return Reading(UNKNOWN, LEGS_HIDDEN)


def lowered(box: tuple, stood: tuple) -> bool:
    """Whether a box's top is well below where it was standing, in the same place.

    Walking away also lowers the top under a high camera, but narrows the box as much.
    """
    height = max(stood[3] - stood[1], 1.0)
    shift = abs((box[0] + box[2] - stood[0] - stood[2]) / 2)
    return (
        box[1] - stood[1] >= SAT_DROP * height
        and shift <= SAT_SHIFT * height
        and box[2] - box[0] >= SAT_WIDTH * (stood[2] - stood[0])
    )


def _visibility(pose: Pose, indexes: list[int]) -> float:
    """The mean visibility of the points that are seen, of those given."""
    seen = [pose.points[i, 2] for i in indexes if pose.seen(i)]
    return round(float(np.mean(seen)), 2) if seen else 0.0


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
    """How fast someone moves over the last MOVEMENT_WINDOW seconds, in heights a second."""

    def __init__(self):
        # time, left, right, bottom, height
        self._seen: deque[tuple[float, float, float, float, float]] = deque()

    def add(self, time: float, box: tuple, camera: tuple[float, float] = (0.0, 0.0)) -> None:
        """`camera` is how far the whole picture has moved so far, to take away."""
        x1, y1, x2, y2 = box
        self._seen.append((time, x1 - camera[0], x2 - camera[0], y2 - camera[1], y2 - y1))
        while time - self._seen[0][0] > MOVEMENT_WINDOW:
            self._seen.popleft()

    def speed(self) -> float | None:
        """None until half a window of positions has been seen."""
        if len(self._seen) < 3 or self._seen[-1][0] - self._seen[0][0] < MOVEMENT_WINDOW / 2:
            return None
        (t0, left0, right0, bottom0, h0), (t1, left1, right1, bottom1, h1) = (
            self._seen[0],
            self._seen[-1],
        )
        height = max(float(np.median([seen[4] for seen in self._seen])), 1.0)
        left, right = left1 - left0, right1 - right0
        sideways = min(abs(left), abs(right)) if left * right > 0 else 0.0
        feet = hypot(sideways, bottom1 - bottom0) / height
        w0, w1 = max(right0 - left0, 1.0), max(right1 - left1, 1.0)
        taller, wider = np.log(max(h1, 1.0) / max(h0, 1.0)), np.log(w1 / w0)
        scale = min(abs(taller), abs(wider)) if taller * wider > 0 else 0.0
        return float(max(feet, sideways / height + scale)) / (t1 - t0)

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
        self._candidate_last = now  # when the candidate was last seen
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
        upright = {guess, self._candidate} == UPRIGHT_POSTURES
        if guess == self.state:
            # Standing and walking by turns: the other goes on being seen while it keeps coming
            if not upright or now - self._candidate_last > HOLD:
                self._candidate = None
            return None
        if guess != self._candidate:
            if upright and now - self._candidate_last <= HOLD:
                self._candidate = guess  # still upright: the wait goes on
            else:
                self._candidate, self._candidate_since, self._candidate_poses = guess, now, 0
        self._candidate_last = now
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
