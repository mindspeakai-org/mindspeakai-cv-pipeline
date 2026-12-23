"""A posture learned from labelled poses, for where the rules in `posture` can't tell.

The rules say unknown for about a quarter of the poses read in development footage, mostly
when legs are hidden or unclear (PHASE_9A_1.md). Where they do answer they are right 90% of the
time. So the rules keep the first word, and only a pose they leave unknown goes to the learned
model.

One pose, its person's box and the furniture under it become a fixed set of numbers
(`features`): the box's shape, thirteen body points relative to the box with how visible each
is, the torso's, thighs' and shins' directions against the picture's vertical, the knees' and
hips' angles, and how much of the box rests on a seat or a bed. A random forest, trained by
`evaluation/posture_learning.py` and stored as JSON, turns them into sitting, standing or lying.
Only numpy is needed to use it. Walking is still told by movement (`posture.combine`), and
bending, which no labelled footage shows, only by the rules.

Where the forest is less sure than its `unsure` threshold, chosen on development footage, the
answer stays unknown, with the rules' reason.
"""

import json
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import numpy as np

from .pose import VISIBLE, Pose
from .posture import LEARNED, UNKNOWN, Reading
from .scene import Detection

POINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)  # nose, arms, hips, legs
SIDES = ((11, 23, 25, 27), (12, 24, 26, 28))  # shoulder, hip, knee, ankle
SEATS = ("chair", "couch", "bed")
NAMES = (
    "box_shape",
    *(f"p{i}_{axis}" for i in POINTS for axis in ("x", "y", "seen")),
    "torso_x",
    "torso_y",
    "torso_length",
    *(f"{side}_{part}_{axis}" for side in "lr" for part in ("thigh", "shin") for axis in "xy"),
    *(f"{side}_{joint}" for side in "lr" for joint in ("knee", "hip")),
    "legs_length",
    "upper_seen",
    "lower_seen",
    *(f"on_{seat}" for seat in SEATS),
)

# Extended v2 features add missing-landmark indicators, orientation/box geometry and optional
# short-window temporal motion (camera-compensated speed and deltas).
V2_EXTRA_NAMES = (
    "missing_upper",
    "missing_lower",
    "missing_hips",
    "missing_knees",
    "missing_ankles",
    "torso_abs_vertical",
    "shoulder_tilt",
    "hip_tilt",
    "shoulder_span_norm",
    "hip_span_norm",
    "head_to_hip_ratio",
    "hip_to_bottom_ratio",
    "speed_cam_comp",
    "speed_prev_delta",
    "box_height_delta",
    "box_top_delta",
    "box_y_variance",
    "torso_y_delta",
)
NAMES_V2 = NAMES + V2_EXTRA_NAMES


def features(pose: Pose, box: tuple, furniture: list[Detection] = ()) -> np.ndarray:
    """The pose as numbers, in the order of NAMES. Points are relative to the box's centre, in
    shares of its longer side; directions are unit vectors, x to the right and y down."""
    points = pose.points
    x1, y1, x2, y2 = box
    width, height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    size = max(width, height)
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    found = [np.log(width / height)]
    for i in POINTS:
        x, y = (points[i, :2] - centre) / size
        found += [x, y, points[i, 2]]
    shoulders, hips = points[[11, 12], :2].mean(axis=0), points[[23, 24], :2].mean(axis=0)
    torso = _direction(shoulders, hips)
    found += [*torso, hypot(*(hips - shoulders)) / size]
    limbs, joints, legs = [], [], []
    for shoulder, hip, knee, ankle in SIDES:
        s, h, k, a = (points[i, :2] for i in (shoulder, hip, knee, ankle))
        limbs += [*_direction(h, k), *_direction(k, a)]
        joints += [_bend(h, k, a), _bend(s, h, k)]
        legs.append((hypot(*(k - h)) + hypot(*(a - k))) / size)
    found += limbs + joints + [max(legs)]
    seen = points[:, 2] >= VISIBLE
    found += [seen[11:25].mean(), seen[25:33].mean()]
    for seat in SEATS:
        found.append(max((_resting(box, d.bbox) for d in furniture if d.label == seat), default=0))
    return np.asarray(found, float)


def features_v2(
    pose: Pose,
    box: tuple,
    furniture: list[Detection] = (),
    temporal: dict[str, float] | None = None,
) -> np.ndarray:
    """Extended feature vector (v2): v1 features + missingness, geometry, orientation & motion."""
    base = features(pose, box, furniture)
    points = pose.points
    x1, y1, x2, y2 = box
    width, height = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    size = max(width, height)
    seen = points[:, 2] >= VISIBLE

    missing_upper = float(1.0 - seen[[11, 12, 13, 14]].mean())
    missing_lower = float(1.0 - seen[[25, 26, 27, 28]].mean())
    missing_hips = float(1.0 - seen[[23, 24]].mean())
    missing_knees = float(1.0 - seen[[25, 26]].mean())
    missing_ankles = float(1.0 - seen[[27, 28]].mean())

    shoulders = points[[11, 12], :2].mean(axis=0)
    hips = points[[23, 24], :2].mean(axis=0)
    torso = _direction(shoulders, hips)
    torso_abs_vertical = abs(torso[1])

    shoulder_vec = _direction(points[11, :2], points[12, :2])
    hip_vec = _direction(points[23, :2], points[24, :2])
    shoulder_tilt = float(abs(shoulder_vec[1]))
    hip_tilt = float(abs(hip_vec[1]))
    shoulder_span = float(hypot(*(points[12, :2] - points[11, :2])) / size)
    hip_span = float(hypot(*(points[24, :2] - points[23, :2])) / size)

    nose_y = float(points[0, 1])
    hip_y = float(hips[1])
    head_to_hip = float(np.clip((hip_y - nose_y) / height, -1.0, 2.0))
    hip_to_bottom = float(np.clip((y2 - hip_y) / height, -1.0, 2.0))

    temp = temporal or {}
    extra = np.asarray(
        [
            missing_upper,
            missing_lower,
            missing_hips,
            missing_knees,
            missing_ankles,
            torso_abs_vertical,
            shoulder_tilt,
            hip_tilt,
            shoulder_span,
            hip_span,
            head_to_hip,
            hip_to_bottom,
            float(temp.get("speed_cam_comp", 0.0) or 0.0),
            float(temp.get("speed_prev_delta", 0.0) or 0.0),
            float(temp.get("box_height_delta", 0.0) or 0.0),
            float(temp.get("box_top_delta", 0.0) or 0.0),
            float(temp.get("box_y_variance", 0.0) or 0.0),
            float(temp.get("torso_y_delta", 0.0) or 0.0),
        ],
        dtype=float,
    )
    vec = np.concatenate([base, extra])
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _direction(start: np.ndarray, end: np.ndarray) -> tuple[float, float]:
    dx, dy = end - start
    length = hypot(dx, dy)
    return (dx / length, dy / length) if length > 0 else (0.0, 0.0)


def _bend(a: np.ndarray, joint: np.ndarray, c: np.ndarray) -> float:
    """The cosine of the angle at `joint`: 1 folded flat, -1 straight."""
    u, v = a - joint, c - joint
    lengths = hypot(*u) * hypot(*v)
    return float(np.dot(u, v) / lengths) if lengths > 0 else 0.0


def _resting(box: tuple, seat: tuple) -> float:
    """The share of the lower half of the box that lies within the seat's box."""
    x1, y1, x2, y2 = box
    lower = (x1, (y1 + y2) / 2, x2, y2)
    w = min(lower[2], seat[2]) - max(lower[0], seat[0])
    h = min(lower[3], seat[3]) - max(lower[1], seat[1])
    area = (lower[2] - lower[0]) * (lower[3] - lower[1])
    return float(max(0.0, w) * max(0.0, h) / area) if area > 0 else 0.0


def reading(
    model: "PostureModel",
    pose: Pose | None,
    box: tuple,
    furniture: list,
    rule: Reading,
    temporal: dict[str, float] | None = None,
) -> Reading:
    """The rules' reading where they answer; where they leave a pose unknown, the model's, if it
    is sure enough. Evidence is then the model's probability."""
    if pose is None or rule.posture != UNKNOWN:
        return rule
    vec = (
        features_v2(pose, box, furniture, temporal)
        if model.feature_version >= 2
        else features(pose, box, furniture)
    )
    posture, probability = model.predict(vec)
    return Reading(posture, LEARNED, probability) if posture else rule


@dataclass(frozen=True)
class Tree:
    """One decision tree, as scikit-learn grows them: at a node, go left if the feature is at
    most the threshold; a leaf (left == -1) holds each class's share."""

    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    shares: np.ndarray  # (nodes, classes)

    def leaf(self, values: np.ndarray) -> np.ndarray:
        node = 0
        while self.left[node] >= 0:
            go_left = values[self.feature[node]] <= self.threshold[node]
            node = self.left[node] if go_left else self.right[node]
        return self.shares[node]

    @classmethod
    def grown(cls, tree) -> "Tree":
        """One of scikit-learn's own, as its forests keep them (`tree_`)."""
        values = tree.value[:, 0, :]
        shares = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
        return cls(tree.children_left, tree.children_right, tree.feature, tree.threshold, shares)

    def to_dict(self) -> dict:
        return {
            "left": self.left.tolist(),
            "right": self.right.tolist(),
            "feature": self.feature.tolist(),
            "threshold": self.threshold.tolist(),  # exact: a split sits between samples
            "shares": [[round(v, 4) for v in row] for row in self.shares.tolist()],
        }

    @classmethod
    def from_dict(cls, found: dict) -> "Tree":
        return cls(
            np.asarray(found["left"], int),
            np.asarray(found["right"], int),
            np.asarray(found["feature"], int),
            np.asarray(found["threshold"], float),
            np.asarray(found["shares"], float),
        )


@dataclass(frozen=True)
class PostureModel:
    """A trained random forest: the class most of its trees' leaves favour, if likely enough."""

    classes: tuple[str, ...]
    trees: tuple[Tree, ...]
    unsure: float  # under this probability, the answer is unknown
    feature_version: int = 1
    temperature: float = 1.0  # >0: simple confidence calibration before thresholding
    version_id: str = "builtin-9a1"

    def probabilities(self, values: np.ndarray) -> np.ndarray:
        values = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        raw = np.mean([tree.leaf(values) for tree in self.trees], axis=0)
        if self.temperature != 1.0 and self.temperature > 0:
            clipped = np.clip(raw, 1e-6, 1.0)
            scaled = np.exp(np.log(clipped) / self.temperature)
            return scaled / np.maximum(scaled.sum(), 1e-12)
        return raw

    def predict(self, values: np.ndarray) -> tuple[str | None, float]:
        """The posture, or None when unsure, and the model's probability for its choice."""
        found = self.probabilities(values)
        best = int(found.argmax())
        return (self.classes[best] if found[best] >= self.unsure else None), float(found[best])

    def to_dict(self) -> dict:
        feature_names = list(NAMES_V2) if self.feature_version >= 2 else list(NAMES)
        return {
            "version_id": self.version_id,
            "feature_version": self.feature_version,
            "temperature": self.temperature,
            "features": feature_names,
            "classes": list(self.classes),
            "unsure": self.unsure,
            "trees": [tree.to_dict() for tree in self.trees],
        }

    @classmethod
    def from_dict(cls, found: dict) -> "PostureModel":
        feat = found["features"]
        if feat == list(NAMES):
            feature_version = 1
        elif feat == list(NAMES_V2):
            feature_version = 2
        else:
            raise ValueError("The model was trained on other features")
        return cls(
            tuple(found["classes"]),
            tuple(Tree.from_dict(tree) for tree in found["trees"]),
            float(found["unsure"]),
            feature_version=int(found.get("feature_version", feature_version)),
            temperature=float(found.get("temperature", 1.0)),
            version_id=str(found.get("version_id", "unknown")),
        )

    @classmethod
    def load(cls, path: Path) -> "PostureModel":
        return cls.from_dict(json.loads(Path(path).read_text()))
