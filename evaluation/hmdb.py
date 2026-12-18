"""HMDB51 clips whose landmarks were cached by extract_dataset.py.

HMDB51 (Kuehne et al., ICCV 2011) is licensed CC BY 4.0. Its file names describe each clip:

    <source video>_<class>_<body>_<camera>_<people>_<view>_<quality>_<number>.avi

body: f full, u upper, h head, l lower. camera: cm moving, nm still. view: fr front, ba back,
le left, ri right. Clips cut from the same source video share people and scenery, so they must
stay on one side of a train/test split.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cvpipeline.landmarks import ClipLandmarks

# Hand-to-face activities, which look alike as skeletons.
ACTIVITIES = ["brush_hair", "drink", "eat", "smoke"]
# Everyday movement the model is shown as "not an activity".
BACKGROUND = ["chew", "talk", "smile", "laugh", "wave", "clap"]
# Never trained on: a sound model must answer "unsure" or background for these.
UNKNOWN = ["pour", "shoot_gun", "punch", "throw"]


@dataclass(frozen=True)
class Clip:
    name: str
    label: str
    role: str  # "activity", "background" or "unknown"
    source: str  # the source video, which must not be split
    body: str
    camera: str
    view: str
    quality_tag: str
    usable: bool  # passed cvpipeline.quality.check
    pose_coverage: float
    hand_coverage: float
    folder: Path

    def landmarks(self) -> ClipLandmarks:
        return ClipLandmarks.load(self.folder / "landmarks.npz")


def role_of(label: str) -> str:
    if label in ACTIVITIES:
        return "activity"
    if label in BACKGROUND:
        return "background"
    if label in UNKNOWN:
        return "unknown"
    raise ValueError(label)


def parse(name: str, label: str) -> dict:
    head, body, camera, _people, view, quality, _number = name.rsplit("_", 6)
    source = head.removesuffix(f"_{label}")
    return {"source": source, "body": body, "camera": camera, "view": view, "quality_tag": quality}


def load(cache: Path) -> list[Clip]:
    clips = []
    for found in sorted(cache.glob("*/*/quality.json")):
        folder = found.parent
        label = folder.parent.name
        try:
            role = role_of(label)
        except ValueError:
            continue
        result = json.loads(found.read_text())
        quality = result.get("quality")
        clips.append(
            Clip(
                name=folder.name,
                label=label,
                role=role,
                usable=bool(quality and quality["ok"]),
                pose_coverage=quality["pose_coverage"] if quality else 0.0,
                hand_coverage=quality["hand_coverage"] if quality else 0.0,
                folder=folder,
                **parse(folder.name, label),
            )
        )
    return clips


def source_folds(clips: list[Clip], count: int = 5, seed: int = 0) -> list[set[str]]:
    """Split source videos into folds, spreading each class's sources evenly."""
    rng = np.random.default_rng(seed)
    folds: list[set[str]] = [set() for _ in range(count)]
    placed: set[str] = set()
    for label in sorted({c.label for c in clips}):
        sources = sorted({c.source for c in clips if c.label == label} - placed)
        rng.shuffle(sources)
        sizes = [sum(c.source in fold for c in clips) for fold in folds]
        order = list(np.argsort(sizes, kind="stable"))
        for i, source in enumerate(sources):
            folds[order[i % count]].add(source)
            placed.add(source)
    return folds
