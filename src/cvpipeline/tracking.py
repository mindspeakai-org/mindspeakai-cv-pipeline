"""Follow people from frame to frame by their boxes, with ByteTrack's method.

ByteTrack (Zhang et al., ECCV 2022, MIT licence) matches boxes to tracks in two passes: first the
boxes a scene reports, then weak boxes, which only continue tracks that are already being
followed. A person half hidden behind a sofa often scores too low to report, but is still the
same person. This is a small implementation of that idea for a home camera, written for this
project rather than copied:

- Time is seconds, not frames. Frames arrive 2 to 15 times a second and pauses happen, so every
  wait and every prediction uses the time between frames.
- A track is `tentative` until it has been matched CONFIRM_HITS times in a row, then `confirmed`.
  An unmatched tentative track is dropped, so a single wrong box never becomes a person.
- A confirmed track that is not matched is `lost`: its box is predicted, never observed, and it
  can be matched again for LOST_SECONDS. Its predicted movement slows down, because people who
  disappear indoors have usually stopped behind something. Then it has `ended` for good.
- Track numbers count up from 1 and are never reused. They mean "the same box as before", never
  who someone is.
"""

from dataclasses import dataclass, field
from math import exp

import numpy as np
from scipy.optimize import linear_sum_assignment

from .scene import Detection, overlap

TENTATIVE, CONFIRMED, LOST, ENDED = "tentative", "confirmed", "lost", "ended"

MATCH_IOU = 0.2  # first pass: reported boxes against followed and lost tracks
WEAK_IOU = 0.5  # second pass: weak boxes against tracks followed until now
TENTATIVE_IOU = 0.3
CONFIRM_HITS = 3
LOST_SECONDS = 5.0  # of time being watched; a pause doesn't count
SLOW_DOWN_SECONDS = 1.0  # a lost track's predicted speed falls by e in this time
INSIDE_ANOTHER = 0.7  # share of a new box inside a followed person's: part of that person

# Kalman filter noise, in units of the person's height: how far a box can wander unexplained.
_ACCELERATION = 1.0  # heights per second squared
_POSITION_NOISE = 0.05  # of a height, for the box's centre in one detection
_SIZE_NOISE = 0.1  # of the width or height, which change as people sit or turn


@dataclass(eq=False)
class Track:
    """One person followed from box to box. `box` is the observed one when `observed`."""

    track_id: int
    state: str
    box: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max in frame pixels
    observed: bool  # matched to a box in the latest frame; otherwise `box` is predicted
    confidence: float | None  # the matched box's score, None when not observed
    first_seen: float  # seconds
    last_seen: float  # when it was last observed
    hits: int = 1  # matches in a row while tentative
    lost_since: float | None = None
    _mean: np.ndarray = field(default_factory=lambda: np.zeros(8), repr=False)
    _covariance: np.ndarray = field(default_factory=lambda: np.eye(8), repr=False)
    _updated: float = 0.0  # when the filter was last moved on

    @property
    def confirmed(self) -> bool:
        return self.state in (CONFIRMED, LOST)


class Tracker:
    """Tracks for one camera. Call `update` with each frame's people, in time order."""

    def __init__(self):
        self.tracks: list[Track] = []
        self._next_id = 1
        self._now = 0.0

    def update(
        self, now: float, people: list[Detection], weak: list[Detection] = ()
    ) -> list[Track]:
        """Match this frame's boxes and return the tracks that ended because of it.

        `now` is seconds of time watched and must not go backwards. `people` are the reported
        boxes, `weak` those under the reporting threshold.
        """
        now = max(now, self._now)
        self._now = now
        for track in self.tracks:
            _predict(track, now)
            track.observed, track.confidence = False, None

        followed = [t for t in self.tracks if t.state == CONFIRMED]
        lost = [t for t in self.tracks if t.state == LOST]
        tentative = [t for t in self.tracks if t.state == TENTATIVE]

        # 1. Reported boxes against everyone already confirmed, followed or lost.
        pairs, unmatched_tracks, unmatched = _associate(followed + lost, people, MATCH_IOU)
        for track, detection in pairs:
            _observe(track, detection, now)
        # 2. Weak boxes may only continue someone followed until this frame.
        still_followed = [t for t in unmatched_tracks if t.state == CONFIRMED]
        pairs, _, _ = _associate(still_followed, weak, WEAK_IOU)
        for track, detection in pairs:
            _observe(track, detection, now)
        # 3. New tracks waiting to be confirmed.
        pairs, _, unmatched = _associate(tentative, unmatched, TENTATIVE_IOU)
        for track, detection in pairs:
            _observe(track, detection, now)
            track.hits += 1
            if track.hits >= CONFIRM_HITS:
                track.state = CONFIRMED

        ended = []
        for track in self.tracks:
            if track.observed:
                continue
            if track.state == TENTATIVE:
                track.state = ENDED
            elif track.state == CONFIRMED:
                track.state, track.lost_since = LOST, now
            elif track.state == LOST and now - track.lost_since > LOST_SECONDS:
                track.state = ENDED
            if track.state == ENDED:
                ended.append(track)
        self.tracks = [t for t in self.tracks if t.state != ENDED]

        # Largest first, so that part of a new person isn't taken for another person either.
        seen = [t.box for t in self.tracks if t.observed]
        for detection in sorted(unmatched, key=lambda d: -_area(d.bbox)):
            if not any(_inside(detection.bbox, box) >= INSIDE_ANOTHER for box in seen):
                self.tracks.append(self._start(detection, now))
                seen.append(detection.bbox)
        return ended

    def predict_only(self, now: float) -> list[Track]:
        """Advance Kalman predictions on a frame where the detector was skipped.

        Tracks are NEVER marked `observed` here and never newly confirmed from predictions.
        Existing CONFIRMED tracks keep their state while predicted (never turning LOST merely
        because the detector did not run), subject to the caller's bounded staleness limit.
        """
        now = max(now, self._now)
        self._now = now
        ended = []
        for track in self.tracks:
            _predict(track, now)
            track.observed, track.confidence = False, None
            if track.state == LOST and track.lost_since is not None:
                if now - track.lost_since > LOST_SECONDS:
                    track.state = ENDED
                    ended.append(track)
        self.tracks = [t for t in self.tracks if t.state != ENDED]
        return ended

    def interrupt(self) -> None:
        """The camera stopped for a while: nobody is followed, but everyone may be found again.

        Their predicted movement stops, so after the gap they are matched where they were.
        """
        for track in self.tracks:
            track.observed, track.confidence = False, None
            track._mean[4:] = 0
            if track.state == CONFIRMED:
                track.state, track.lost_since = LOST, self._now
        tentative = [t for t in self.tracks if t.state == TENTATIVE]
        self.tracks = [t for t in self.tracks if t.state != TENTATIVE]
        for track in tentative:
            track.state = ENDED

    def end_all(self) -> list[Track]:
        """End every track, for example after a long gap. Returns the confirmed ones."""
        ended = [t for t in self.tracks if t.confirmed]
        for track in self.tracks:
            track.state = ENDED
        self.tracks = []
        return ended

    def _start(self, detection: Detection, now: float) -> Track:
        x1, y1, x2, y2 = detection.bbox
        height = max(y2 - y1, 1.0)
        mean = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0, 0, 0, 0], float)
        spread = np.array([0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 0.2, 0.2]) * height
        track = Track(
            track_id=self._next_id,
            state=TENTATIVE,
            box=tuple(float(v) for v in detection.bbox),
            observed=True,
            confidence=detection.confidence,
            first_seen=now,
            last_seen=now,
            _mean=mean,
            _covariance=np.diag(spread**2),
            _updated=now,
        )
        self._next_id += 1
        return track


def _associate(
    tracks: list[Track], detections: list[Detection], least: float
) -> tuple[list[tuple[Track, Detection]], list[Track], list[Detection]]:
    """Pairs with the most overlap in total, each at least `least` IoU; and what is left."""
    if not tracks or not detections:
        return [], list(tracks), list(detections)
    iou = np.array([[overlap(_whole(t.box), d.bbox) for d in detections] for t in tracks])
    rows, columns = linear_sum_assignment(-iou)
    pairs = [
        (tracks[r], detections[c]) for r, c in zip(rows, columns, strict=True) if iou[r, c] >= least
    ]
    paired_tracks = {id(t) for t, _ in pairs}
    paired = {id(d) for _, d in pairs}
    return (
        pairs,
        [t for t in tracks if id(t) not in paired_tracks],
        [d for d in detections if id(d) not in paired],
    )


def _whole(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    return tuple(int(round(v)) for v in box)


def _area(box: tuple) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _inside(box: tuple, other: tuple) -> float:
    """Share of `box` inside `other`."""
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    area = _area(box)
    return max(width, 0) * max(height, 0) / area if area > 0 else 0.0


def _predict(track: Track, now: float) -> None:
    """Move the filter on to `now`: a constant speed, slowing down while lost."""
    dt = now - track._updated
    if dt <= 0:
        return
    track._updated = now
    if track.state == LOST:
        track._mean[4:] *= exp(-dt / SLOW_DOWN_SECONDS)
        track._mean[6:] = 0  # its size stays as it was last seen
    move = np.eye(8)
    move[:4, 4:] = np.eye(4) * dt
    height = max(track._mean[3], 1.0)
    q = (_ACCELERATION * height) ** 2
    block = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]) * q
    noise = np.zeros((8, 8))
    for i in range(4):
        noise[np.ix_([i, i + 4], [i, i + 4])] = block
    track._mean = move @ track._mean
    track._covariance = move @ track._covariance @ move.T + noise
    track._mean[2:4] = np.maximum(track._mean[2:4], 1.0)
    track.box = _corners(track._mean)


def _observe(track: Track, detection: Detection, now: float) -> None:
    """Correct the filter with a box, and report that box as where the person is."""
    x1, y1, x2, y2 = detection.bbox
    measured = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], float)
    height = max(y2 - y1, 1.0)
    noise = np.diag(
        np.array([_POSITION_NOISE * height, _POSITION_NOISE * height, _SIZE_NOISE * (x2 - x1),
                  _SIZE_NOISE * height]) ** 2 + 1.0
    )  # fmt: skip
    project = np.hstack([np.eye(4), np.zeros((4, 4))])
    innovation = project @ track._covariance @ project.T + noise
    gain = track._covariance @ project.T @ np.linalg.inv(innovation)
    track._mean = track._mean + gain @ (measured - project @ track._mean)
    track._covariance = (np.eye(8) - gain @ project) @ track._covariance
    track.box = tuple(float(v) for v in detection.bbox)
    track.observed, track.confidence = True, detection.confidence
    track.last_seen = now
    if track.state == LOST:
        track.state, track.lost_since = CONFIRMED, None


def _corners(mean: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, width, height = mean[:4]
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
