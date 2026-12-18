"""How well the scene detector finds people, household objects and pets in COCO photos.

  uv run python evaluation/scene_coco.py ~/datasets/coco --images 500 --model yolox_tiny

Needs `annotations/instances_val2017.json` from COCO 2017 in that folder; the photos it uses are
downloaded into `val2017/` on first run. The same sample of photos is used every time.

Detections from another detector can be scored on the same photos with --detections, a JSON
object of image id -> [[class_id, x_min, y_min, x_max, y_max, confidence], ...] using COCO's
80-class order. Keep its confidence threshold at 0.05 or lower so precision can be traded for
recall when scoring.
"""

import argparse
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from cvpipeline.scene import DEFAULT_DETECTOR, HOUSEHOLD, LABELS, PETS, SceneDetector

LOW = 0.05  # keep weak detections so that thresholds can be compared afterwards
OVERLAP = 0.5  # a detection is right if it overlaps a real object this much (IoU)
THRESHOLDS = (0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
LARGE = {"chair", "couch", "bed", "dining table", "tv", "refrigerator", "microwave", "oven"}
GROUPS = {
    "people": {"person"},
    "furniture and appliances": LARGE,
    "small household objects": HOUSEHOLD - LARGE,
    "pets": PETS,
}
# The categories this project asked for first. All of them are COCO classes.
NAMED = [
    "person", "chair", "couch", "bed", "dining table", "tv", "laptop", "cell phone", "remote",
    "keyboard", "mouse", "bottle", "cup", "bowl", "book", "backpack", "handbag", "fork", "spoon",
    "knife", "refrigerator", "microwave", "oven", "cat", "dog",
]  # fmt: skip


def sample(coco: dict, count: int) -> list[dict]:
    images = sorted(coco["images"], key=lambda image: image["id"])
    return random.Random(0).sample(images, min(count, len(images)))


def fetch(images: list[dict], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def get(image: dict) -> None:
        path = folder / image["file_name"]
        if not path.exists():
            with urllib.request.urlopen(image["coco_url"], timeout=60) as reply:
                path.write_bytes(reply.read())

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, images))


def detect(images: list[dict], folder: Path, model: str, size: int | None) -> tuple[dict, list]:
    detector = SceneDetector(model, size, min_confidence=LOW)
    found, took = {}, []
    for image in images:
        bgr = cv2.imread(str(folder / image["file_name"]), cv2.IMREAD_COLOR)
        start = time.perf_counter()
        detections = detector.detect(bgr)
        took.append((time.perf_counter() - start) * 1000)
        found[str(image["id"])] = [[d.class_id, *d.bbox, d.confidence] for d in detections]
    return found, took


def truth(coco: dict, images: list[dict]) -> dict[int, list]:
    """Real objects per photo, as [class_id, x_min, y_min, x_max, y_max, is_crowd]."""
    ids = {image["id"] for image in images}
    order = {category["id"]: LABELS.index(category["name"]) for category in coco["categories"]}
    boxes: dict[int, list] = {image_id: [] for image_id in ids}
    for annotation in coco["annotations"]:
        if annotation["image_id"] in ids:
            x, y, w, h = annotation["bbox"]
            boxes[annotation["image_id"]].append(
                [order[annotation["category_id"]], x, y, x + w, y + h, annotation["iscrowd"]]
            )
    return boxes


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    top_left = np.maximum(box[:2], others[:, :2])
    bottom_right = np.minimum(box[2:], others[:, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=1)
    area = lambda b: np.prod(b[..., 2:] - b[..., :2], axis=-1)  # noqa: E731
    return inter / (area(box) + area(others) - inter + 1e-9)


def match(found: dict, real: dict[int, list], class_id: int) -> tuple[list, int]:
    """(confidence, correct) for every detection of a class, and how many real ones there are."""
    scored, total = [], 0
    for image_id, objects in real.items():
        truths = np.array([o[1:5] for o in objects if o[0] == class_id], dtype=float).reshape(-1, 4)
        crowd = np.array([o[5] for o in objects if o[0] == class_id], dtype=bool)
        total += int((~crowd).sum())
        used = np.zeros(len(truths), dtype=bool)
        mine = [d for d in found.get(str(image_id), []) if d[0] == class_id]
        mine.sort(key=lambda d: -d[5])
        for detection in mine:
            if len(truths) == 0:
                scored.append((detection[5], False))
                continue
            overlaps = iou(np.array(detection[1:5], dtype=float), truths)
            overlaps[used & ~crowd] = 0
            best = int(overlaps.argmax())
            if overlaps[best] < OVERLAP:
                scored.append((detection[5], False))
            elif crowd[best]:
                continue  # inside a crowd: neither right nor wrong, as in COCO's own scoring
            else:
                used[best] = True
                scored.append((detection[5], True))
    return scored, total


def average_precision(scored: list, total: int) -> float | None:
    if total == 0:
        return None
    scored = sorted(scored, key=lambda s: -s[0])
    correct = np.cumsum([s[1] for s in scored])
    if len(scored) == 0:
        return 0.0
    precision = correct / np.arange(1, len(scored) + 1)
    recall = correct / total
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.diff(np.concatenate([[0], recall]))
    return float(np.sum(steps * envelope))


def at(scored: list, total: int, threshold: float) -> dict:
    kept = [correct for confidence, correct in scored if confidence >= threshold]
    right = sum(kept)
    return {
        "precision": round(right / len(kept), 3) if kept else None,
        "recall": round(right / total, 3) if total else None,
        "found": len(kept),
        "real": total,
    }


def score(found: dict, real: dict[int, list]) -> dict:
    by_class = {}
    for class_id, label in enumerate(LABELS):
        scored, total = match(found, real, class_id)
        by_class[label] = (scored, total)

    def group_result(labels: set[str]) -> dict:
        scored = [s for label in labels for s in by_class[label][0]]
        total = sum(by_class[label][1] for label in labels)
        precisions = [average_precision(*by_class[label]) for label in labels]
        precisions = [p for p in precisions if p is not None]
        return {
            "ap50": round(float(np.mean(precisions)), 3) if precisions else None,
            "at": {str(t): at(scored, total, t) for t in THRESHOLDS},
        }

    return {
        "groups": {name: group_result(labels) for name, labels in GROUPS.items()},
        "classes": {
            label: {
                "ap50": None
                if (ap := average_precision(*by_class[label])) is None
                else round(ap, 3),
                "real": by_class[label][1],
            }
            for label in NAMED
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("coco", type=Path, help="folder with annotations/instances_val2017.json")
    parser.add_argument("--images", type=int, default=500)
    parser.add_argument("--model", default=DEFAULT_DETECTOR)
    parser.add_argument("--size", type=int, help="input size, if not the model's own")
    parser.add_argument("--detections", type=Path, help="score these instead of running a model")
    parser.add_argument("--list", action="store_true", help="print the photos' paths and stop")
    args = parser.parse_args()

    coco = json.loads((args.coco / "annotations" / "instances_val2017.json").read_text())
    images = sample(coco, args.images)
    folder = args.coco / "val2017"
    fetch(images, folder)
    if args.list:
        print("\n".join(str(folder / image["file_name"]) for image in images))
        return

    result: dict = {"images": len(images)}
    if args.detections:
        found = json.loads(args.detections.read_text())
        result["detector"] = args.detections.name
    else:
        found, took = detect(images, folder, args.model, args.size)
        steady = np.array(took[1:])
        result["detector"] = f"{args.model} at {args.size or 'its own size'}"
        result["median_ms"] = round(float(np.median(steady)), 1)
    result |= score(found, truth(coco, images))
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
