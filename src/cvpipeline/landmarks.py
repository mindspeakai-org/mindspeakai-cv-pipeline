"""The landmark data for one clip, and how it is stored."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# MediaPipe pose indices used across the package.
NOSE = 0
SHOULDERS = (11, 12)
ELBOWS = (13, 14)
WRISTS = (15, 16)

LEFT, RIGHT = 0, 1


@dataclass
class ClipLandmarks:
    """Landmarks per frame. NaN means "not detected".

    "Left" and "right" are the person's own, not the side of the image.
    """

    fps: float
    width: int
    height: int
    pose: np.ndarray  # (frames, 33, 4): x and y as a fraction of the image, z, visibility
    pose_world: np.ndarray  # (frames, 33, 3): metres, centred on the hips
    hands: np.ndarray  # (frames, 2, 21, 3): [LEFT, RIGHT], x and y as a fraction, z
    people: np.ndarray  # (frames,): number of distinct people seen

    @property
    def frames(self) -> int:
        return len(self.pose)

    @property
    def duration(self) -> float:
        return self.frames / self.fps

    def between(self, start: float, end: float) -> "ClipLandmarks":
        """Only the part from `start` to `end`, in seconds."""
        part = slice(max(0, round(start * self.fps)), max(0, round(end * self.fps)))
        kept = {name: getattr(self, name)[part] for name in ("pose", "pose_world", "hands")}
        return replace(self, **kept, people=self.people[part])

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> "ClipLandmarks":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                fps=float(data["fps"]),
                width=int(data["width"]),
                height=int(data["height"]),
                pose=data["pose"],
                pose_world=data["pose_world"],
                hands=data["hands"],
                people=data["people"],
            )
