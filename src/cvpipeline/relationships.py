"""General-purpose human-object relationship features and learned classifier interface (Phase 9E.5).

Extracts scale-normalised geometric, motion, occlusion and contact features between a person's
hand and a tracked object—without hard-coding category names or absolute proximity rules.
A lightweight trained classifier (logistic regression or MLP exported as JSON/numpy) can be
loaded via `RelationshipModel.load()`. When no trained model is present, the caller falls back
to the existing rule-based relationship logic in `interactions.py`.

Never generates invented pseudo-labels as ground truth; training requires genuinely labelled
HOI examples (e.g. HICO-DET, V-COCO, EPIC-KITCHENS or reviewed home recordings).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

RELATIONSHIPS: tuple[str, ...] = (
    "no_interaction",
    "approaching",
    "reaching",
    "touching",
    "holding",
    "picking_up",
    "carrying",
    "using",
    "putting_down",
    "releasing",
    "transferring",
)

FEATURE_NAMES: tuple[str, ...] = (
    "palm_to_box_dist",  # body scales, 0 when inside box
    "palm_to_centre_dist",  # body scales
    "wrist_to_centre_dist",  # body scales
    "inside_box",  # 0 or 1
    "box_scale_ratio",  # object diagonal / body scale
    "hand_speed",  # body scales / s
    "obj_speed",  # body scales / s
    "speed_ratio",  # min(h,o) / max(h,o)
    "velocity_cosine",  # [-1, 1], 0 if either stationary
    "closing_speed",  # positive when hand approaches object
    "relative_speed",  # ||v_hand - v_obj|| in body scales / s
    "contact_duration_s",  # continuous seconds within contact distance
    "obj_disp_since_contact",  # body scales
    "obj_disp_before_contact",  # body scales
    "obj_confidence",  # detector / temporal label confidence
    "obj_observed",  # 1 if freshly detected this frame, else 0
    "obj_uncertainty",  # normalised entropy [0, 1]
    "obj_age_s",  # seconds since last fresh observation
    "occlusion_ratio",  # fraction of box covered by person boxes
    "pose_visibility",  # mean visibility of wrist/elbow/shoulder
    "elbow_angle_norm",  # elbow angle / 180
    "hand_height_rel_shoulder",  # (shoulder_y - palm_y) / body_scale
    "palm_to_mouth_dist",  # body scales
    "palm_to_ear_dist",  # body scales
    "other_hand_dist_ratio",  # min dist / other hand dist (transfer cue)
    "missing_hand_vel",  # 1 if velocity unavailable
    "missing_obj_vel",  # 1 if object velocity unavailable
    "missing_face",  # 1 if mouth/ear unavailable
)


@dataclass(frozen=True)
class RelationshipPrediction:
    relation: str
    scores: dict[str, float]
    uncertainty: float  # normalised entropy [0, 1]
    source: str = "learned_relationship"


def extract_features(
    *,
    palm_xy: tuple[float, float] | None,
    wrist_xy: tuple[float, float] | None,
    body_scale: float,
    obj_box: tuple[float, float, float, float],
    hand_vel: tuple[float, float] | None = None,
    obj_vel: tuple[float, float] | None = None,
    contact_duration_s: float = 0.0,
    obj_disp_since_contact: float = 0.0,
    obj_disp_before_contact: float = 0.0,
    obj_confidence: float = 0.0,
    obj_observed: bool = False,
    obj_uncertainty: float = 1.0,
    obj_age_s: float = 0.0,
    occlusion_ratio: float = 0.0,
    pose_visibility: float = 0.0,
    elbow_angle_deg: float | None = None,
    shoulder_y: float | None = None,
    mouth_xy: tuple[float, float] | None = None,
    ear_xy: tuple[float, float] | None = None,
    other_hand_dist: float | None = None,
) -> np.ndarray:
    """Build a fixed-length float32 feature vector with explicit missingness flags."""
    scale = max(float(body_scale), 1.0)
    x1, y1, x2, y2 = (float(v) for v in obj_box)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    diag = float(np.hypot(x2 - x1, y2 - y1))

    if palm_xy is not None:
        px, py = float(palm_xy[0]), float(palm_xy[1])
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        palm_box_dist = float(np.hypot(dx, dy) / scale)
        palm_centre_dist = float(np.hypot(cx - px, cy - py) / scale)
        inside = 1.0 if (x1 <= px <= x2 and y1 <= py <= y2) else 0.0
        h_rel_sh = float((shoulder_y - py) / scale) if shoulder_y is not None else 0.0
        p_mouth = float(np.hypot(mouth_xy[0] - px, mouth_xy[1] - py) / scale) if mouth_xy else 2.0
        p_ear = float(np.hypot(ear_xy[0] - px, ear_xy[1] - py) / scale) if ear_xy else 2.0
        missing_face = 0.0 if (mouth_xy is not None or ear_xy is not None) else 1.0
    else:
        palm_box_dist = palm_centre_dist = 2.0
        inside = 0.0
        h_rel_sh = 0.0
        p_mouth = p_ear = 2.0
        missing_face = 1.0

    wrist_centre = (
        float(np.hypot(cx - wrist_xy[0], cy - wrist_xy[1]) / scale) if wrist_xy else 2.0
    )

    missing_hv = 1.0 if hand_vel is None else 0.0
    missing_ov = 1.0 if obj_vel is None else 0.0
    hv = np.asarray(hand_vel if hand_vel is not None else (0.0, 0.0), dtype=np.float64) / scale
    ov = np.asarray(obj_vel if obj_vel is not None else (0.0, 0.0), dtype=np.float64) / scale
    h_spd = float(np.linalg.norm(hv))
    o_spd = float(np.linalg.norm(ov))
    spd_ratio = float(min(h_spd, o_spd) / max(h_spd, o_spd, 1e-4)) if (h_spd > 0.05 or o_spd > 0.05) else 0.0
    vel_cos = (
        float(np.dot(hv, ov) / (h_spd * o_spd))
        if (h_spd > 0.08 and o_spd > 0.08)
        else 0.0
    )
    rel_spd = float(np.linalg.norm(hv - ov))

    if palm_xy is not None and hand_vel is not None:
        to_obj = np.asarray([cx - palm_xy[0], cy - palm_xy[1]], dtype=np.float64)
        tn = float(np.linalg.norm(to_obj))
        closing = float(np.dot(hv, to_obj / tn)) if tn > 1e-4 else 0.0
    else:
        closing = 0.0

    other_ratio = (
        float(np.clip(palm_centre_dist / max(other_hand_dist / scale, 1e-3), 0.0, 5.0))
        if other_hand_dist is not None
        else 0.0
    )

    return np.asarray(
        [
            min(palm_box_dist, 5.0),
            min(palm_centre_dist, 5.0),
            min(wrist_centre, 5.0),
            inside,
            min(diag / scale, 5.0),
            min(h_spd, 5.0),
            min(o_spd, 5.0),
            spd_ratio,
            vel_cos,
            float(np.clip(closing, -5.0, 5.0)),
            min(rel_spd, 5.0),
            min(float(contact_duration_s), 30.0),
            min(float(obj_disp_since_contact) / scale, 5.0),
            min(float(obj_disp_before_contact) / scale, 5.0),
            float(np.clip(obj_confidence, 0.0, 1.0)),
            1.0 if obj_observed else 0.0,
            float(np.clip(obj_uncertainty, 0.0, 1.0)),
            min(float(obj_age_s), 30.0),
            float(np.clip(occlusion_ratio, 0.0, 1.0)),
            float(np.clip(pose_visibility, 0.0, 1.0)),
            float(np.clip((elbow_angle_deg or 90.0) / 180.0, 0.0, 1.0)),
            float(np.clip(h_rel_sh, -3.0, 3.0)),
            min(p_mouth, 5.0),
            min(p_ear, 5.0),
            other_ratio,
            missing_hv,
            missing_ov,
            missing_face,
        ],
        dtype=np.float32,
    )


class RelationshipModel:
    """Lightweight JSON/numpy relationship classifier (linear or 1-hidden-layer MLP)."""

    def __init__(self, data: dict[str, Any]):
        self.labels = tuple(data["labels"])
        self.feature_names = tuple(data.get("feature_names", FEATURE_NAMES))
        self.mean = np.asarray(data["mean"], dtype=np.float64)
        self.std = np.maximum(np.asarray(data["std"], dtype=np.float64), 1e-6)
        self.kind = data.get("kind", "linear")
        self.temperature = max(float(data.get("temperature", 1.0)), 1e-3)
        self.layers = [
            (np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64))
            for w, b in data["layers"]
        ]

    @classmethod
    def load(cls, path: Path) -> "RelationshipModel | None":
        if not path.is_file():
            return None
        return cls(json.loads(path.read_text()))

    def predict(self, feats: np.ndarray) -> RelationshipPrediction:
        x = (np.asarray(feats, dtype=np.float64) - self.mean) / self.std
        for idx, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if idx < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        x = x / self.temperature
        x -= x.max()
        probs = np.exp(x)
        probs /= max(float(probs.sum()), 1e-12)
        entropy = float(-np.sum(np.clip(probs, 1e-12, 1.0) * np.log(np.clip(probs, 1e-12, 1.0))) / max(np.log(len(probs)), 1e-9))
        scores = {label: round(float(p), 4) for label, p in zip(self.labels, probs, strict=True)}
        best = self.labels[int(np.argmax(probs))]
        return RelationshipPrediction(best, scores, entropy)
