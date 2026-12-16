"""Decide whether a take is usable for training."""

from dataclasses import asdict, dataclass

import numpy as np

from .landmarks import SHOULDERS, WRISTS, ClipLandmarks

MIN_DURATION = 1.0
MIN_POSE = 0.9
MIN_SHOULDERS = 0.9
MIN_WRIST = 0.6
MAX_CROWDED = 0.1
VISIBLE = 0.5


@dataclass
class Quality:
    ok: bool
    problems: list[str]
    duration: float
    pose_coverage: float  # share of frames with a person
    wrist_coverage: float  # share of frames with a wrist in view (the better of the two)
    hand_coverage: float  # share of frames with finger detail for at least one hand
    crowded: float  # share of frames with more than one person

    def to_dict(self) -> dict:
        return asdict(self)


def check(clip: ClipLandmarks, needs_hands: bool = True) -> Quality:
    """Check a take. Background clips (doing nothing) don't need hands in view.

    Finger detail is reported but never required: a hand behind the head while combing is
    normal, and the wrist still carries the motion.
    """
    pose = float((~np.isnan(clip.pose[:, 0, 0])).mean())
    shoulders = float(_in_view(clip, SHOULDERS).all(axis=1).mean())
    wrist = float(_in_view(clip, WRISTS).mean(axis=0).max())
    hand = float((~np.isnan(clip.hands[:, :, 0, 0])).any(axis=1).mean())
    crowded = float((clip.people > 1).mean())

    problems = []
    if clip.duration < MIN_DURATION:
        problems.append("The clip is too short")
    if pose < MIN_POSE:
        problems.append("The person isn't visible for the whole clip")
    elif shoulders < MIN_SHOULDERS:
        problems.append("Both shoulders need to be in view")
    elif needs_hands and wrist < MIN_WRIST:
        problems.append("The active hand is out of view too often")
    if crowded > MAX_CROWDED:
        problems.append("More than one person is in view")

    return Quality(
        ok=not problems,
        problems=problems,
        duration=round(clip.duration, 2),
        pose_coverage=round(pose, 3),
        wrist_coverage=round(wrist, 3),
        hand_coverage=round(hand, 3),
        crowded=round(crowded, 3),
    )


def _in_view(clip: ClipLandmarks, joints: tuple[int, ...]) -> np.ndarray:
    """(frames, joints) booleans. The model also guesses joints outside the image."""
    points = clip.pose[:, list(joints)]
    inside = ((points[..., :2] >= 0) & (points[..., :2] <= 1)).all(axis=-1)
    return inside & (points[..., 3] >= VISIBLE)
