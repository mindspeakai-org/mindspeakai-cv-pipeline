"""Person detectors compared on the same frames: who they find, what they invent, how fast.

  uv run python evaluation/detectors.py FOOTAGE --out detectors.json \\
      --candidates yolox_tiny@416,dfine_n@512 [--every 5]

Development footage only (PHASE_9A_1.md): every candidate sees exactly the same decoded frames,
one after another, with the same number of threads. Each keeps its person boxes down to FLOOR,
so the scores at any threshold above it are exactly those of the detector run at that threshold
(a box at or above a threshold can only be thinned by a stronger one).

- posture footage (GMDCSA24 subjects 1 and 2, the stage 2 clips), one person at a time: a
  labelled frame with a person box counts towards recall, by labelled posture and by scenario
  group; any box beyond the first, in any frame, is a box on nobody (`extra`), which stands in
  for precision since this footage has no boxes.
- CAVIAR's three development clips, every person boxed: precision and recall at IoU MATCH,
  people under TALL pixels and the corridor's unlabelled far end being "don't care", as in
  human.py.

`rtmo_s` is MMPose's RTMO-s (Apache 2.0), a one-stage detector that also gives body points,
from the ONNX file at --rtmo. It is compared here only; it isn't part of the pipeline.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from human import (
    CAVIAR,
    FAR_END,
    MATCH,
    TALL,
    _ignored,
    _iou,
    caviar_truth,
    posture_clips,
)

from cvpipeline.device import video_images
from cvpipeline.scene import PERSON, SceneDetector

FLOOR = 0.05  # boxes kept, so that any threshold from here up can be scored afterwards
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8)
_RTMO_PAD = 114


class Rtmo:
    """RTMO-s: boxes for people only, and 17 COCO body points each (not used here)."""

    size = 640

    def __init__(self, path: Path):
        self._net = cv2.dnn.readNetFromONNX(str(path))

    def people(self, bgr: np.ndarray) -> list[tuple[tuple, float]]:
        height, width = bgr.shape[:2]
        scale = min(self.size / height, self.size / width)
        fitted = cv2.resize(bgr, (int(width * scale), int(height * scale)))
        square = np.full((self.size, self.size, 3), _RTMO_PAD, np.uint8)
        square[: fitted.shape[0], : fitted.shape[1]] = fitted
        self._net.setInput(cv2.dnn.blobFromImage(square))
        dets, _ = self._net.forward(["dets", "keypoints"])
        found = []
        for x1, y1, x2, y2, score in dets[0]:
            if score >= FLOOR:
                box = np.clip(np.array([x1, y1, x2, y2]) / scale, 0, [width, height] * 2)
                found.append((tuple(int(v) for v in box), float(score)))
        return found


class Candidate:
    def __init__(self, spec: str, rtmo: Path | None):
        self.name = spec
        model, _, size = spec.partition("@")
        if model == "rtmo_s":
            self._rtmo, self._scene = Rtmo(rtmo), None
        else:
            self._rtmo = None
            self._scene = SceneDetector(model, int(size) if size else None, min_confidence=0.99)
        self.times: list[float] = []

    def people(self, bgr: np.ndarray) -> list[tuple[tuple, float]]:
        started = time.perf_counter()
        if self._rtmo is not None:
            found = self._rtmo.people(bgr)
        else:
            found = [
                (d.bbox, d.confidence)
                for d in self._scene.detect(bgr, weak_people=FLOOR)
                if d.label == PERSON
            ]
        self.times.append((time.perf_counter() - started) * 1000)
        return found


def run(candidates: list[Candidate], root: Path, every: int, limit: int | None) -> dict:
    posture = defaultdict(list)  # candidate -> [(label, scenario, [scores])]
    for name, scenario, path, truth, fps in posture_clips(root, "dev")[:limit]:
        for index, (time_ms, image) in enumerate(video_images(root / path, 10.0, fps)):
            if index % every:
                continue
            label = next((s for s, a, b in truth if a <= time_ms / 1000 < b), None)
            for candidate in candidates:
                scores = [score for _, score in candidate.people(image)]
                posture[candidate.name].append((label, scenario, sorted(scores, reverse=True)))
        print(name, file=sys.stderr, flush=True)
    boxes = defaultdict(list)  # candidate -> [(care, ignore, [(box, score)])]
    for path, labels in CAVIAR["dev"]:
        truth = caviar_truth(root / Path(path).parent / labels)
        far = FAR_END.get(Path(path).name, -1)
        for index, (time_ms, image) in enumerate(video_images(root / path, 10.0)):
            real = truth.get(round(time_ms * 25 / 1000))
            if real is None or index % max(1, every // 2):
                continue
            care = {i: b for i, b in real.items() if b[3] - b[1] >= TALL and b[3] > far}
            ignore = [b for b in real.values() if b[3] - b[1] < TALL or b[3] <= far]
            if far >= 0:
                ignore.append((0, 0, image.shape[1], far))
            for candidate in candidates:
                boxes[candidate.name].append((care, ignore, candidate.people(image)))
        print(path, file=sys.stderr, flush=True)
    return {
        c.name: {
            "posture_footage": _presence(posture[c.name]),
            "caviar": _boxes(boxes[c.name]),
            "ms": _spread(c.times),
        }
        for c in candidates
    }


def _presence(frames: list) -> dict:
    """At each threshold: recall over labelled frames, by label and by scenario; extra boxes."""
    found = {}
    for threshold in THRESHOLDS:
        hits, seen = defaultdict(int), defaultdict(int)
        extra = 0
        for label, scenario, scores in frames:
            strong = sum(s >= threshold for s in scores)
            extra += max(0, strong - 1)
            if label is None:
                continue
            for group in ("all", f"label/{label}", f"scenario/{scenario}"):
                seen[group] += 1
                hits[group] += strong > 0
        found[str(threshold)] = {
            "recall": {g: round(hits[g] / seen[g], 4) for g in sorted(seen)},
            "extra_boxes_per_100_frames": round(100 * extra / max(1, len(frames)), 2),
        }
    labelled = sum(1 for label, _, _ in frames if label is not None)
    return {"frames": len(frames), "labelled_frames": labelled, "at": found}


def _boxes(frames: list) -> dict:
    found = {}
    for threshold in THRESHOLDS:
        tp = fp = fn = 0
        for care, ignore, detections in frames:
            matched = set()
            for box, _ in sorted(
                (d for d in detections if d[1] >= threshold), key=lambda d: -d[1]
            ):  # strongest first, each to the free labelled person it overlaps most
                best = max(
                    ((i, _iou(box, r)) for i, r in care.items() if i not in matched),
                    key=lambda x: x[1],
                    default=(None, 0),
                )
                if best[1] >= MATCH:
                    matched.add(best[0])
                    tp += 1
                elif not _ignored(box, care, ignore):
                    fp += 1
            fn += len(care) - len(matched)
        found[str(threshold)] = {
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
            "false_boxes": fp,
            "missed": fn,
        }
    return {"frames": len(frames), "at": found}


def _spread(values: list[float]) -> dict:
    return {
        "median": round(statistics.median(values), 1),
        "p95": round(float(np.percentile(values, 95)), 1),
        "calls": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("footage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidates", required=True, help="model@size, comma-separated")
    parser.add_argument("--every", type=int, default=5, help="score every Nth frame at 10/s")
    parser.add_argument("--limit", type=int, help="only the first posture clips")
    parser.add_argument(
        "--threads", type=int, help="OpenCV's threads (it ignores OMP_NUM_THREADS); all if unset"
    )
    parser.add_argument("--rtmo", type=Path, help="RTMO-s ONNX file, for rtmo_s")
    args = parser.parse_args()
    if args.threads:
        cv2.setNumThreads(args.threads)
    for reserved in ("stage8-holdout", "stage9-holdout", "stage5-charades"):
        assert reserved not in str(args.footage)
    started, load = time.perf_counter(), os.getloadavg()
    candidates = [Candidate(spec, args.rtmo) for spec in args.candidates.split(",")]
    found = {
        "split": "dev",
        "every": args.every,
        "threads": cv2.getNumThreads(),
        "load_at_start": [round(v, 2) for v in load],
        "candidates": run(candidates, args.footage, args.every, args.limit),
        "seconds": round(time.perf_counter() - started, 1),
        "load_at_end": [round(v, 2) for v in os.getloadavg()],
    }
    args.out.write_text(json.dumps(found, indent=2) + "\n")


if __name__ == "__main__":
    main()
