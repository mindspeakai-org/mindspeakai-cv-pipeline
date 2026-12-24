"""Learned multimodal action fusion interface (Phase 9E.6).

Replaces absolute semantic vetoes (e.g. "phone detected -> drinking impossible") with a
calibrated learned classifier (linear / MLP exported as JSON + numpy) over continuous evidence
from all available modalities:

- Video appearance (MoViNet video_head scores + entropy + freshness + missingness mask)
- Body movement (MovementModel shares + velocity/elbow/distance cues + missingness mask)
- Object evidence (top detector/verifier class scores, uncertainty, observed flag, age,
  hand-object velocity agreement + missingness mask)
- Temporal context (visit duration, prior action evidence, motion sequence statistics)

Trained with **modality dropout** so the model degrades gracefully when objects, hands or
video predictions are missing or noisy. Returns explicit `uncertain` / `unknown` when no
class exceeds the calibrated acceptance boundary.

If no trained Phase 9E fusion artifact exists at `CVPIPELINE_FUSION_MODEL` or
`data/learned_fusion.json`, callers fall back transparently to the existing `fusion.py`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DATA_PATH = Path(__file__).parent / "data" / "learned_fusion.json"

SUPPORTED_ACTIVITIES: tuple[str, ...] = (
    "drinking",
    "eating",
    "combing_hair",
    "brushing_teeth",
    "adjusting_hair",
    "using_phone",
    "phone_at_ear",
    "typing",
    "using_mouse",
    "reading",
    "writing",
    "waving",
    "holding",
    "picking_up",
    "putting_down",
    "carrying",
    "pouring",
    "hand_at_face",
    "sitting_quietly",
    "unknown",
)

# Canonical soft object groups encoded as continuous probability features (no hard vetoes!)
OBJECT_CHANNELS: tuple[str, ...] = (
    "bottle", "cup", "glass", "bowl", "phone", "remote", "mouse", "keyboard",
    "laptop", "book", "toothbrush", "spoon", "fork", "food",
)
VIDEO_CHANNELS: tuple[str, ...] = ("drinking", "eating", "combing_hair", "smoking", "pouring", "other")
MOVE_CHANNELS: tuple[str, ...] = ("hand_to_mouth", "combing_hair", "waving", "other")


@dataclass(frozen=True)
class MultimodalInput:
    """Continuous, uncertainty-aware evidence for one person at one moment."""

    video_scores: dict[str, float] | None = None
    video_age_s: float = 0.0
    move_scores: dict[str, float] | None = None
    object_probs: dict[str, float] | None = None  # from tracker/verifier (never hard-vetoed)
    object_uncertainty: float = 1.0
    object_observed: bool = False
    object_age_s: float = 0.0
    hand_obj_vel_cosine: float = 0.0
    hand_obj_dist: float = 2.0  # body scales
    palm_mouth_dist: float = 2.0
    palm_ear_dist: float = 2.0
    elbow_angle_deg: float | None = None
    hand_speed: float = 0.0
    visit_duration_s: float = 0.0
    previous_action_prob: float = 0.0
    hands_visible: float = 0.0  # 0, 0.5 or 1.0


@dataclass(frozen=True)
class FusionPrediction:
    activity: str
    confidence: float
    uncertainty: float  # normalised Shannon entropy [0, 1]
    scores: dict[str, float]
    status: str  # "supported", "uncertain", "unknown"
    source: str = "learned_fusion"


def vectorise(inp: MultimodalInput) -> np.ndarray:
    """Encode all modalities + explicit missingness masks into a fixed float32 vector."""
    vs = inp.video_scores or {}
    v_missing = 0.0 if inp.video_scores else 1.0
    v_vec = [float(vs.get(k, 0.0)) for k in VIDEO_CHANNELS]
    v_arr = np.asarray(v_vec, dtype=np.float64)
    v_ent = _entropy(v_arr) if (not v_missing and v_arr.sum() > 0) else 1.0

    ms = inp.move_scores or {}
    m_missing = 0.0 if inp.move_scores else 1.0
    m_vec = [float(ms.get(k, 0.0)) for k in MOVE_CHANNELS]

    op = inp.object_probs or {}
    o_missing = 0.0 if inp.object_probs else 1.0
    o_vec = [float(op.get(k, 0.0)) for k in OBJECT_CHANNELS]

    return np.asarray(
        [
            *v_vec,
            v_ent,
            min(float(inp.video_age_s), 10.0),
            v_missing,
            *m_vec,
            m_missing,
            *o_vec,
            float(np.clip(inp.object_uncertainty, 0.0, 1.0)),
            1.0 if inp.object_observed else 0.0,
            min(float(inp.object_age_s), 30.0),
            o_missing,
            float(np.clip(inp.hand_obj_vel_cosine, -1.0, 1.0)),
            min(float(inp.hand_obj_dist), 5.0),
            min(float(inp.palm_mouth_dist), 5.0),
            min(float(inp.palm_ear_dist), 5.0),
            float(np.clip((inp.elbow_angle_deg or 90.0) / 180.0, 0.0, 1.0)),
            min(float(inp.hand_speed), 5.0),
            min(float(inp.visit_duration_s), 30.0),
            float(np.clip(inp.previous_action_prob, 0.0, 1.0)),
            float(np.clip(inp.hands_visible, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


def _entropy(vals: np.ndarray) -> float:
    s = float(vals.sum())
    if s <= 1e-12 or len(vals) <= 1:
        return 1.0
    p = np.clip(vals / s, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / np.log(len(vals)))


class LearnedFusion:
    """Calibrated lightweight fusion model (logistic regression or MLP stored as JSON)."""

    def __init__(self, data: dict[str, Any]):
        self.labels = tuple(data["labels"])
        self.mean = np.asarray(data["mean"], dtype=np.float64)
        self.std = np.maximum(np.asarray(data["std"], dtype=np.float64), 1e-6)
        self.temperature = max(float(data.get("temperature", 1.0)), 1e-3)
        self.accept_threshold = float(data.get("accept_threshold", 0.55))
        self.uncertain_threshold = float(data.get("uncertain_threshold", 0.30))
        self.layers = [
            (np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64))
            for w, b in data["layers"]
        ]

    @classmethod
    def load_default(cls, path: Path | None = None) -> "LearnedFusion | None":
        target = path or Path(os.environ.get("CVPIPELINE_FUSION_MODEL", str(DATA_PATH)))
        if not target.is_file():
            return None
        return cls(json.loads(target.read_text()))

    def predict(self, inp: MultimodalInput) -> FusionPrediction:
        x = (vectorise(inp).astype(np.float64) - self.mean) / self.std
        for idx, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if idx < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        x = x / self.temperature
        x -= x.max()
        probs = np.exp(x)
        probs /= max(float(probs.sum()), 1e-12)
        entropy = _entropy(probs)
        scores = {label: round(float(p), 4) for label, p in zip(self.labels, probs, strict=True)}
        top_i = int(np.argmax(probs))
        top_label, top_p = self.labels[top_i], float(probs[top_i])
        if top_label == "unknown" or top_p < self.uncertain_threshold or entropy >= 0.90:
            status = "unknown"
            activity = "unknown"
        elif top_p >= self.accept_threshold and entropy < 0.72:
            status = "supported"
            activity = top_label
        else:
            status = "uncertain"
            activity = top_label
        return FusionPrediction(activity, top_p, entropy, scores, status)
