"""How somebody moves, as numbers: from their body points alone, whatever is or isn't in their hand.

`interactions` keeps the last seconds of each followed person's body points, and clears them when
it is no longer certain who somebody is. `measure` turns those into signals at an even rate: where
each hand is from the mouth, the ears, the head and its shoulder, how the elbow bends, how fast and
which way it goes, how the head, the shoulders and the back are held. `describe` sums them up over
the last half second to the last eight, in the order of `NAMES`. Models learn from those over at
most two seconds (`Movement.learned`): a recorded clip is a few seconds long, so over eight it
would teach them how long the clip was. The longer ones are for what repeats, which rules look for.

- Everything is relative to the person: distances are in body scales (about the width of their
  shoulders), so it matters little how far away they are, and hands are placed from their own
  shoulders, so it matters little whether they or the camera move.
- The hands are told apart. The one that came nearer the face comes first in the numbers, the other
  second, and `Movement.hand` says which it was: a person who drinks with the left hand is learned
  from one who does it with the right.
- Only what has been seen up to now is used. A point that isn't visible is missing, never at zero,
  and how much was missing is told too.
- Times are seconds, so an uneven or a low frame rate changes how much is known, not what it means.

`rows` does the same for a recorded clip, as monitoring would have measured it at the time.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .hands import LEFT, RIGHT, SIDES
from .landmarks import ClipLandmarks
from .pose import VISIBLE

WINDOWS = (0.5, 1.0, 2.0, 4.0, 8.0)  # seconds
RATE = 10.0  # signals a second
SPAN = int(WINDOWS[-1] * RATE)
GAP = 0.6  # seconds unseen, up to which a point is taken to have moved evenly
LATE = 0.35  # and for which one is where it was last seen
MISSING = -1.0  # a number for what wasn't seen; distances and shares are never below 0

UPPER = 25  # the points kept: down to the hips
NOSE, EARS, MOUTH, HIPS = 0, {LEFT: 7, RIGHT: 8}, (9, 10), (23, 24)
SHOULDER, ELBOW = {LEFT: 11, RIGHT: 12}, {LEFT: 13, RIGHT: 14}
HAND = {LEFT: (15, 17, 19), RIGHT: (16, 18, 20)}  # the wrist and the rough points of the hand
USED = (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24)

# One value a tick for each hand, and for the body
OF_HAND = (
    "to_mouth", "to_head", "to_ear", "to_shoulder", "elbow", "height", "outward", "speed",
    "acceleration", "rising", "outgoing",
)  # fmt: skip
OF_BODY = ("shoulders", "tilt", "head_turn", "head_drop", "lean", "torso", "body_speed", "sinking")
# What is told of each, over a window
SUMS = ("mean", "least", "most")
AT_FACE, SWING = 0.6, 0.12  # body scales: near the mouth; the least that counts as to and fro
_FIRST, _SECOND = "near", "other"  # the hand that came nearer the face, and the other
NAMES = (
    *(f"{hand}_{name}_{how}_{window:g}" for window in WINDOWS for hand in (_FIRST, _SECOND)
      for name in OF_HAND for how in SUMS),
    *(f"{name}_{how}_{window:g}" for window in WINDOWS for name in OF_BODY for how in SUMS),
    *(f"{hand}_{name}_{window:g}" for window in WINDOWS[2:] for hand in (_FIRST, _SECOND)
      for name in ("at_mouth", "visits", "swings", "path", "straight")),
    *(f"{hand}_seen_{window:g}" for window in WINDOWS for hand in (_FIRST, _SECOND)),
    "near_is_left",
)  # fmt: skip
LONGEST_LEARNED = 2.0  # seconds


def _window(name: str) -> float:
    last = name.rpartition("_")[2]
    return float(last) if last.replace(".", "").isdigit() else 0.0


_LEARNED = np.array([_window(name) <= LONGEST_LEARNED for name in NAMES])
LEARNED = tuple(name for name, kept in zip(NAMES, _LEARNED, strict=True) if kept)


@dataclass(frozen=True)
class Signals:
    """The last eight seconds at an even rate, the latest last. NaN where something wasn't seen."""

    hands: np.ndarray  # (2, SPAN, len(OF_HAND)): left, right
    body: np.ndarray  # (SPAN, len(OF_BODY))
    known: float  # seconds of it since the person was first seen

    def of(self, side: str, name: str, seconds: float) -> np.ndarray:
        """One hand's signal over the last seconds."""
        return self.hands[SIDES.index(side), -_ticks(seconds) :, OF_HAND.index(name)]


@dataclass(frozen=True)
class Movement:
    values: np.ndarray  # in the order of NAMES
    hand: str | None  # the one that came nearer the face, None if neither was seen
    seen: float  # share of the last two seconds in which it was

    @property
    def learned(self) -> np.ndarray:
        """Those a model learns from, in the order of LEARNED."""
        return self.values[_LEARNED]


def _ticks(seconds: float) -> int:
    return max(1, round(seconds * RATE))


def measure(points: Iterable[tuple[float, np.ndarray]], clock: float, scale: float) -> Signals:
    """The signals of one person at `clock`, from (seconds, (points, 3) x, y and visibility),
    oldest first. What is dated after `clock` isn't looked at."""
    since = clock - WINDOWS[-1] - GAP
    kept = [(t, p) for t, p in points if since <= t <= clock + 1e-6]
    ticks = clock - np.arange(SPAN - 1, -1, -1) / RATE
    places = {i: np.full((SPAN, 2), np.nan) for i in USED}
    if kept and scale > 0:
        times = np.array([t for t, _ in kept])
        found = np.array([p[list(USED)] for _, p in kept], float)
        for at, index in enumerate(USED):
            seen = found[:, at, 2] >= VISIBLE
            places[index] = _even(times[seen], found[seen, at, :2] / scale, ticks)
    known = float(np.clip(clock - kept[0][0], 0, WINDOWS[-1])) if kept else 0.0

    with np.errstate(invalid="ignore", divide="ignore"):
        mouth, ears = _middle(places, MOUTH), _middle(places, tuple(EARS.values()))
        neck, hips = _middle(places, tuple(SHOULDER.values()), both=True), _middle(places, HIPS)
        nose = places[NOSE]
        hands = np.stack([_of_hand(places, side, mouth, nose, neck) for side in SIDES])
        across = places[SHOULDER[LEFT]] - places[SHOULDER[RIGHT]]
        back = neck - hips
        going = _rate_of(neck)
        body = np.column_stack(
            [
                np.hypot(*across.T),  # narrow when they stand sideways
                np.abs(across[:, 1]) / np.maximum(np.hypot(*across.T), 1e-6),
                np.abs(nose[:, 0] - ears[:, 0]),
                nose[:, 1] - ears[:, 1],  # below the ears when they look down
                np.degrees(np.arctan2(np.abs(back[:, 0]), -back[:, 1])) / 90,  # 0 is upright
                np.hypot(*back.T),  # short when they bend towards the camera
                np.hypot(*going.T),
                going[:, 1],
            ]
        )
    return Signals(hands, body, known)


def _of_hand(places: dict, side: str, mouth, nose, neck) -> np.ndarray:
    wrist, *rest = (places[i] for i in HAND[side])
    # The middle of what is seen of the hand, if the wrist is
    hand = _mean([wrist, *(np.where(np.isnan(wrist), np.nan, p) for p in rest)])
    shoulder, elbow = places[SHOULDER[side]], places[ELBOW[side]]
    ears = [np.hypot(*(hand - places[i]).T) for i in EARS.values()]
    outward = np.sign(shoulder[:, 0] - neck[:, 0])
    upper, lower = shoulder - elbow, wrist - elbow
    size = np.hypot(*upper.T) * np.hypot(*lower.T)
    bend = np.arccos(np.clip((upper * lower).sum(axis=1) / np.maximum(size, 1e-9), -1, 1))
    going = _rate_of(hand - neck)  # by itself, not with the body
    speed = np.hypot(*going.T)
    return np.column_stack(
        [
            np.hypot(*(hand - mouth).T),
            np.hypot(*(hand - nose).T),
            np.fmin(*ears),
            np.hypot(*(hand - shoulder).T),
            np.degrees(bend) / 180,  # 1 is a straight arm
            neck[:, 1] - hand[:, 1],  # above the shoulders
            (hand[:, 0] - neck[:, 0]) * outward,
            speed,
            np.abs(_rate_of(speed[:, None])[:, 0]),
            -going[:, 1],
            going[:, 0] * outward,
        ]
    )


def describe(signals: Signals) -> Movement:
    """The signals as one row of numbers, in the order of NAMES."""
    head = signals.hands[:, -_ticks(2.0) :, OF_HAND.index("to_head")]
    nearest = [np.nanmin(row) if np.isfinite(row).any() else np.inf for row in head]
    first = int(nearest[1] < nearest[0])
    order = signals.hands[[first, 1 - first]]
    values = []
    for window in WINDOWS:
        values.append(_sums(order[:, -_ticks(window) :]).reshape(-1))
    for window in WINDOWS:
        values.append(_sums(signals.body[None, -_ticks(window) :]).reshape(-1))
    for window in WINDOWS[2:]:
        for hand in order:
            values.append(_repeats(hand[-_ticks(window) :]))
    placed = OF_HAND.index("to_shoulder")
    for window in WINDOWS:
        values.append(np.isfinite(order[:, -_ticks(window) :, placed]).mean(axis=1))
    seen = float(np.isfinite(head[first]).mean())
    values.append([float(first == 0) if seen else MISSING])
    row = np.concatenate(values)
    hand = SIDES[first] if np.isfinite(nearest[first]) else None
    return Movement(np.where(np.isfinite(row), row, MISSING), hand, seen)


def rows(clip: ClipLandmarks, every: float = 0.5, first: float = 1.0) -> np.ndarray:
    """How the person in a recorded clip moves, every half second: (moments, LEARNED)."""
    kept, scales, found, due = [], [], [], first
    for clock, points, scale in recorded(clip):
        kept.append((clock, points))
        scales.append(scale)
        if clock + 1e-6 >= due:
            due += every
            found.append(describe(measure(kept, clock, float(np.median(scales[-50:])))).learned)
    return np.array(found, float).reshape(-1, len(LEARNED))


def recorded(clip: ClipLandmarks):
    """(seconds, body points in pixels, body scale) of a recorded clip, RATE times a second."""
    size = np.array([clip.width, clip.height])
    for index in range(0, clip.frames, max(1, round(clip.fps / RATE))):
        points = clip.pose[index, :UPPER][:, [0, 1, 3]].astype(float)
        if not np.isfinite(points).all():
            continue
        points[:, :2] *= size
        inside_only(points, size)
        seen = points[points[:, 2] >= VISIBLE, 1]
        height = float(np.ptp(seen)) if len(seen) > 1 else float(clip.height)
        yield index / clip.fps, points, body_scale(points, height)


def inside_only(points: np.ndarray, size) -> None:
    """The pose model guesses where a head or a hand outside the picture would be, quite surely:
    mark those as not seen."""
    outside = (points[:, :2] <= 0) | (points[:, :2] >= np.array(size) - 1)
    points[outside.any(axis=1), 2] = 0


def body_scale(points: np.ndarray, height: float) -> float:
    """The size of a body in pixels, about the width of its shoulders whichever way it faces."""
    sizes = [0.12 * height]
    shoulders = points[list(SHOULDER.values())]
    if (shoulders[:, 2] >= VISIBLE).all():
        sizes.append(float(np.hypot(*(shoulders[0, :2] - shoulders[1, :2]))))
        hips = points[list(HIPS)]
        if (hips[:, 2] >= VISIBLE).all():
            torso = shoulders[:, :2].mean(axis=0) - hips[:, :2].mean(axis=0)
            sizes.append(0.65 * float(np.hypot(*torso)))
    return max(sizes)


def visits(to_mouth: np.ndarray, near: float = AT_FACE, far: float = 1.0) -> int:
    """How many times a hand came to the mouth, having been well away from it in between."""
    count, away = 0, True
    for gap in to_mouth[np.isfinite(to_mouth)]:
        if away and gap <= near:
            count, away = count + 1, False
        elif gap >= far:
            away = True
    return count


def swings(values: np.ndarray, least: float = SWING) -> int:
    """How many times something turned back after moving at least `least` one way."""
    values = values[np.isfinite(values)]
    if not len(values):
        return 0
    turns, direction, extreme = 0, 0, values[0]
    for value in values[1:]:
        if direction >= 0 and value > extreme or direction <= 0 and value < extreme:
            if direction == 0 and abs(value - values[0]) < least:
                continue
            direction = direction or (1 if value > values[0] else -1)
            extreme = value
        elif direction and abs(value - extreme) >= least:
            turns, direction, extreme = turns + 1, -direction, value
    return turns


def _sums(rows: np.ndarray) -> np.ndarray:
    """Mean, least and most over time of (things, ticks, signals), ignoring what wasn't seen."""
    seen = np.isfinite(rows)
    count = seen.sum(axis=1)
    none = count == 0
    mean = np.where(seen, rows, 0).sum(axis=1) / np.maximum(count, 1)
    least = np.where(seen, rows, np.inf).min(axis=1)
    most = np.where(seen, rows, -np.inf).max(axis=1)
    found = np.stack([mean, least, most], axis=-1)
    found[none] = np.nan
    return found


def _repeats(hand: np.ndarray) -> list[float]:
    """Of one hand over a window: its share of time at the mouth, how often it came there, how
    often it turned back, how far it went in all, and how straight."""
    gap = hand[:, OF_HAND.index("to_mouth")]
    place = hand[:, [OF_HAND.index("outward"), OF_HAND.index("height")]]
    place = place[np.isfinite(place).all(axis=1)]
    if len(place) < 3:
        return [np.nan] * 5
    steps = np.hypot(*np.diff(place, axis=0).T)
    widest = int(np.ptp(place, axis=0).argmax())
    path = float(steps.sum())
    near = np.isfinite(gap)
    return [
        float((gap[near] <= AT_FACE).mean()) if near.any() else np.nan,
        float(visits(gap)),
        float(swings(place[:, widest])),
        path,
        float(np.hypot(*(place[-1] - place[0]))) / max(path, 1e-6),
    ]


def _even(times: np.ndarray, places: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Where a point was at each tick, between the moments it was seen around it."""
    found = np.full((len(ticks), 2), np.nan)
    if not len(times):
        return found
    after = np.searchsorted(times, ticks - 1e-6)
    before = np.searchsorted(times, ticks + 1e-6) - 1
    inside = (before >= 0) & (after < len(times))
    close = np.zeros(len(ticks), bool)
    close[inside] = times[after[inside]] - times[before[inside]] <= GAP
    late = (before >= 0) & (after >= len(times))  # seen last a moment ago
    close[late] = ticks[late] - times[before[late]] <= LATE
    for axis in range(2):
        found[close, axis] = np.interp(ticks[close], times, places[:, axis])
    return found


def _rate_of(values: np.ndarray) -> np.ndarray:
    """Change a second, over the last two ticks: one alone is mostly the points' trembling."""
    found = np.full(values.shape, np.nan)
    found[2:] = (values[2:] - values[:-2]) * RATE / 2
    return found


def _mean(places: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(places)
    seen = np.isfinite(stacked)
    count = seen.sum(axis=0)
    total = np.where(seen, stacked, 0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _middle(places: dict, indices: tuple, both: bool = False) -> np.ndarray:
    found = [places[i] for i in indices]
    return sum(found) / len(found) if both else _mean(found)
