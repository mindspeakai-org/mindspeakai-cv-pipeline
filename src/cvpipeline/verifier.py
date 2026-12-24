"""Optional second-stage visual object verifier (Phase 9E.3).

Receives tracked object or hand-centred crops and returns structured semantic evidence:

    {
      "track_id": 12,
      "candidates": [
        {"label": "bottle", "probability": 0.68},
        {"label": "phone", "probability": 0.17},
      ],
      "uncertainty": 0.23,
      "status": "tentative",
      "source": "visual_verifier",
      "observed": True,
      "calibrated": False,
    }

Design principles:
- **Zero dependency on temporary directories.** Models are discovered under
  `CVPIPELINE_VERIFIER_DIR` or `~/.cache/cvpipeline/models/verifier/`.
- **Honest calibration.** Raw CLIP/SigLIP cosine similarities are NEVER claimed as calibrated
  probabilities unless a temperature-scaling calibration file (`calibration.json`) is loaded.
  Otherwise `calibrated` is `False` and scores are exposed as normalised evidence (`score`).
- **Pluggable backends**:
  1. `onnx_classifier` — lightweight fine-tuned household classifier (e.g. MobileNetV3-Large
     62-class ONNX export), run directly via OpenCV DNN (zero extra Python dependency).
  2. `clip_onnx` — quantized vision-language encoder (e.g. MobileCLIP or SigLIP) using cached
     text embeddings (`text_embeddings.npz`) and `vision_model_quantized.onnx` when
     `onnxruntime` is available.
- **Crop caching**: Avoids re-classifying unchanged objects via downsampled appearance hash.
- **Configurable household vocabulary** including explicit negative states:
  `unknown_object`, `empty_hand`, `background`, `insufficient_evidence`.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import appearance

DEFAULT_VOCABULARY: tuple[str, ...] = (
    # Communication & electronics
    "phone", "tablet", "remote", "calculator",
    "mouse", "keyboard", "laptop", "headphones",
    # Vessels & drinkware
    "bottle", "mug", "cup", "can", "glass",
    # Grooming & personal care
    "comb", "hairbrush", "toothbrush", "pill_bottle", "personal_care",
    # Reading & stationery
    "book", "notebook", "pen", "pencil",
    # Bags & accessories
    "bag", "handbag", "backpack", "wallet", "pouch", "clock", "watch",
    # Dining & kitchen
    "plate", "bowl", "spoon", "fork", "knife", "scissors",
    # Food
    "food", "fruit", "sandwich", "pizza",
    # Furniture & background
    "chair", "sofa", "table", "bed", "tv",
    # Explicit negative / uncertainty classes
    "unknown_object", "empty_hand", "background", "insufficient_evidence",
)

NEGATIVE_LABELS = frozenset(
    {"unknown_object", "empty_hand", "background", "insufficient_evidence"}
)


def default_verifier_dir() -> Path:
    env = os.environ.get("CVPIPELINE_VERIFIER_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "cvpipeline" / "models" / "verifier"


@dataclass(frozen=True)
class VerifierResult:
    track_id: int | None
    candidates: list[dict[str, Any]]
    uncertainty: float  # normalised Shannon entropy in [0, 1]
    status: str  # "accepted", "tentative", "unknown", "empty"
    source: str
    observed: bool
    calibrated: bool
    inference_ms: float
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "candidates": self.candidates,
            "uncertainty": round(self.uncertainty, 3),
            "status": self.status,
            "source": self.source,
            "observed": self.observed,
            "calibrated": self.calibrated,
            "inference_ms": round(self.inference_ms, 1),
            "cached": self.cached,
        }


def crop_with_context(
    image: np.ndarray,
    box: tuple[float, float, float, float],
    pad_ratio: float = 0.25,
    min_side: int = 24,
) -> np.ndarray | None:
    """Cut a bounding box with symmetric surrounding context, clipped to the frame."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    if bw < min_side * 0.5 or bh < min_side * 0.5:
        return None
    px, py = bw * pad_ratio, bh * pad_ratio
    cx1, cy1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    cx2, cy2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    if cx2 - cx1 < min_side or cy2 - cy1 < min_side:
        return None
    return image[cy1:cy2, cx1:cx2]


def hand_proposal_box(
    palm_xy: tuple[float, float],
    body_scale: float,
    image_shape: tuple[int, ...],
    factor: float = 1.6,
) -> tuple[int, int, int, int]:
    """Generate a square object proposal around a hand when the detector missed an item."""
    h, w = image_shape[:2]
    half = max(32.0, 0.5 * factor * body_scale)
    cx, cy = float(palm_xy[0]), float(palm_xy[1])
    return (
        max(0, int(round(cx - half))),
        max(0, int(round(cy - half))),
        min(w, int(round(cx + half))),
        min(h, int(round(cy + half))),
    )


def normalised_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    n = len(p)
    if n <= 1:
        return 0.0
    return float(-np.sum(p * np.log(p)) / np.log(n))


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-3)
    scaled = np.asarray(logits, dtype=np.float64) / t
    scaled -= scaled.max()
    exps = np.exp(scaled)
    return exps / np.maximum(exps.sum(), 1e-12)


class ObjectVerifier:
    """Unified, optional second-stage crop verifier with appearance caching.

    Call `load_default()` to automatically detect an available local model directory
    without failing if none is installed.
    """

    def __init__(
        self,
        backend: str,
        labels: tuple[str, ...],
        model: Any,
        *,
        temperature: float = 1.0,
        calibrated: bool = False,
        accept_threshold: float = 0.65,
        tentative_threshold: float = 0.35,
        input_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        text_embeddings: np.ndarray | None = None,
        cache_diff: float = 0.18,
    ):
        self.backend = backend
        self.labels = labels
        self._model = model
        self.temperature = temperature
        self.calibrated = calibrated
        self.accept_threshold = accept_threshold
        self.tentative_threshold = tentative_threshold
        self.input_size = input_size
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self._text_embeddings = text_embeddings
        self._cache_diff = cache_diff
        self._cache: dict[int, tuple[np.ndarray, VerifierResult]] = {}

    @property
    def name(self) -> str:
        return self.backend

    @classmethod
    def load_default(cls, folder: Path | None = None) -> "ObjectVerifier | None":
        """Discover a locally installed verifier model without ever using /tmp."""
        base = folder or default_verifier_dir()
        if not base.is_dir():
            return None
        # Priority 1: Fine-tuned household ONNX classifier (runs via OpenCV DNN, fast & small)
        cls_onnx = base / "household_classifier.onnx"
        cls_meta = base / "household_classifier.json"
        if cls_onnx.is_file() and cls_meta.is_file():
            return cls.from_onnx_classifier(cls_onnx, cls_meta)
        # Priority 2: Pretrained vision-language ONNX with precomputed text embeddings
        clip_vision = base / "vision_model_quantized.onnx"
        clip_text = base / "text_embeddings.npz"
        if clip_vision.is_file() and clip_text.is_file():
            try:
                return cls.from_clip_onnx(clip_vision, clip_text, base / "calibration.json")
            except ImportError:
                return None
        return None

    @classmethod
    def from_onnx_classifier(cls, onnx_path: Path, meta_path: Path) -> "ObjectVerifier":
        meta = json.loads(meta_path.read_text())
        labels = tuple(meta["labels"])
        net = cv2.dnn.readNetFromONNX(str(onnx_path))
        return cls(
            backend=meta.get("backend", "household_mobilenetv3"),
            labels=labels,
            model=net,
            temperature=float(meta.get("temperature", 1.0)),
            calibrated=bool(meta.get("calibrated", False)),
            accept_threshold=float(meta.get("accept_threshold", 0.65)),
            tentative_threshold=float(meta.get("tentative_threshold", 0.35)),
            input_size=int(meta.get("input_size", 224)),
            mean=tuple(meta.get("mean", (0.485, 0.456, 0.406))),
            std=tuple(meta.get("std", (0.229, 0.224, 0.225))),
        )

    @classmethod
    def from_clip_onnx(
        cls,
        vision_path: Path,
        text_embeddings_path: Path,
        calibration_path: Path | None = None,
    ) -> "ObjectVerifier":
        import onnxruntime as ort  # optional dependency

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        ort.disable_telemetry_events()
        session = ort.InferenceSession(str(vision_path), opts, providers=["CPUExecutionProvider"])
        with np.load(text_embeddings_path, allow_pickle=False) as data:
            labels = tuple(str(x) for x in data["labels"].tolist())
            vectors = np.asarray(data["vectors"], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-8)

        temp = 0.07  # cosine logit scale fallback (explicitly marked uncalibrated)
        calibrated = False
        accept_th, tent_th = 0.65, 0.35
        if calibration_path is not None and calibration_path.is_file():
            cal = json.loads(calibration_path.read_text())
            temp = float(cal.get("temperature", temp))
            calibrated = bool(cal.get("calibrated", False))
            accept_th = float(cal.get("accept_threshold", accept_th))
            tent_th = float(cal.get("tentative_threshold", tent_th))

        return cls(
            backend="clip_onnx",
            labels=labels,
            model=session,
            temperature=temp,
            calibrated=calibrated,
            accept_threshold=accept_th,
            tentative_threshold=tent_th,
            input_size=224,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            text_embeddings=vectors,
        )

    def clear_cache(self, track_id: int | None = None) -> None:
        if track_id is None:
            self._cache.clear()
        else:
            self._cache.pop(track_id, None)

    def verify(
        self,
        image: np.ndarray,
        box: tuple[float, float, float, float],
        *,
        track_id: int | None = None,
        pad_ratio: float = 0.25,
        top_k: int = 5,
        force: bool = False,
    ) -> VerifierResult:
        crop = crop_with_context(image, box, pad_ratio=pad_ratio)
        if crop is None:
            return VerifierResult(
                track_id=track_id,
                candidates=[{"label": "insufficient_evidence", "score": 1.0}],
                uncertainty=1.0,
                status="empty",
                source=f"visual_verifier:{self.backend}",
                observed=False,
                calibrated=self.calibrated,
                inference_ms=0.0,
            )

        thumb = appearance.picture(crop, (0, 0, crop.shape[1], crop.shape[0]), (16, 16))
        if not force and track_id is not None and thumb is not None and track_id in self._cache:
            prev_thumb, prev_res = self._cache[track_id]
            if float(np.mean(np.abs(thumb - prev_thumb))) < self._cache_diff:
                return VerifierResult(
                    track_id=track_id,
                    candidates=prev_res.candidates,
                    uncertainty=prev_res.uncertainty,
                    status=prev_res.status,
                    source=prev_res.source,
                    observed=True,
                    calibrated=prev_res.calibrated,
                    inference_ms=0.0,
                    cached=True,
                )

        t0 = time.perf_counter()
        logits = self._forward(crop)
        ms = (time.perf_counter() - t0) * 1000.0
        probs = _softmax(logits, temperature=self.temperature)
        entropy = normalised_entropy(probs)
        order = np.argsort(-probs)[:top_k]
        key = "probability" if self.calibrated else "score"
        candidates = [{"label": self.labels[i], key: round(float(probs[i]), 4)} for i in order]

        top_label = self.labels[order[0]]
        top_p = float(probs[order[0]])
        if top_label in NEGATIVE_LABELS:
            status = "unknown"
        elif top_p >= self.accept_threshold and entropy < 0.7:
            status = "accepted"
        elif top_p >= self.tentative_threshold:
            status = "tentative"
        else:
            status = "unknown"

        res = VerifierResult(
            track_id=track_id,
            candidates=candidates,
            uncertainty=entropy,
            status=status,
            source=f"visual_verifier:{self.backend}",
            observed=True,
            calibrated=self.calibrated,
            inference_ms=ms,
            cached=False,
        )
        if track_id is not None and thumb is not None:
            self._cache[track_id] = (thumb, res)
        return res

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return np.transpose(arr, (2, 0, 1))[None].astype(np.float32, copy=False)

    def _forward(self, crop: np.ndarray) -> np.ndarray:
        blob = self._preprocess(crop)
        if self.backend == "clip_onnx":
            vec = self._model.run(["pooler_output"], {"pixel_values": blob})[0]
            vec = vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-8)
            return (self._text_embeddings @ vec.T).ravel()
        self._model.setInput(blob)
        out = self._model.forward()
        return np.asarray(out, dtype=np.float64).ravel()
