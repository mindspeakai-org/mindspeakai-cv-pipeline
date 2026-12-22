"""How the scene detector does on labelled household video, at the threshold it runs with.

  uv run python evaluation/scene_videos.py FOOTAGE --model yolox_tiny --out scene_videos.json

FOOTAGE is a folder with `videos/` and `checks/` laid out as in the earlier home-monitoring
research, which holds the footage and its hand labels. Only the sets below are read; the held-out
sets kept for final tests (`stage8-holdout`, `stage9-holdout`) never are.

- CAVIAR (`videos/caviar`): every person boxed in every frame, in a lobby and a corridor, with
  people entering, leaving and crossing, and frames with nobody in them.
- Two people on a sofa (`videos/stage2-two-person/pexels_4008311.mp4`), both seen the whole clip,
  one passing in front of the other for a moment.
- Charades homes (`videos/stage5-charades`, labels in `checks/stage05_tv`): whether a television
  is in the room, and clips with two people. Homes of all kinds and lighting.
- Pets (`videos/stage8-mixkit`, labels in `checks/stage08_pets`): when a cat or dog is in view.
"""

import argparse
import json
import statistics
import sys
import time
import xml.etree.ElementTree as ElementTree
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from cvpipeline.device import video_images
from cvpipeline.scene import DEFAULT_DETECTOR, Scene, SceneDetector, overlap

OVERLAP = 0.5  # a person box is right if it overlaps the real one this much (IoU)
TALL = 48  # pixels; CAVIAR also boxes people far down the corridor, a few pixels tall
DIM = 60  # mean brightness, 0-255, below which a frame counts as dim
CAVIAR = [
    ("Rest_InChair.mpg", "ricgt.xml"),
    ("EnterExitCrossingPaths1front.mpg", "feecp1gt.xml"),
    ("EnterExitCrossingPaths2cor.mpg", "ceecp2gt.xml"),
]
TWO_PEOPLE = "videos/stage2-two-person/pexels_4008311.mp4"


class Footage:
    """Runs one detector over clips, keeping how long each frame took."""

    def __init__(self, root: Path, detector: SceneDetector):
        self.root = root
        self.detector = detector
        self.times: list[float] = []

    def frames(self, path: str, rate: float):
        scene = Scene(self.detector, "evaluation", source="video")
        for time_ms, image in video_images(self.root / path, rate):
            seen = scene.observe(image, time_ms)
            self.times.append(seen.inference_ms)
            yield time_ms, image, seen


def caviar(footage: Footage) -> dict:
    found = Counter()
    for video, truth in CAVIAR:
        boxes = _caviar_boxes(footage.root / "videos/caviar" / truth)
        for time_ms, _, seen in footage.frames(f"videos/caviar/{video}", rate=5):
            real = boxes.get(round(time_ms * 25 / 1000))
            if real is None:
                continue  # past the labelled frames
            matched = _match([p.bbox for p in seen.people], real)
            tall = [box for box in real if box[3] - box[1] >= TALL]
            found["frames"] += 1
            found["people"] += len(real)
            found["found"] += len(seen.people)
            found["right"] += len(matched)
            found["tall"] += len(tall)
            found["tall_right"] += sum(1 for box in tall if box in matched)
            found["count_right"] += len(seen.people) == len(real)
            found["count_tall_right"] += len(seen.people) == len(tall)
            if not real:
                found["empty"] += 1
                found["empty_right"] += not seen.people
    return {
        "frames": found["frames"],
        "people": found["people"],
        "precision": _share(found["right"], found["found"]),
        "recall": _share(found["right"], found["people"]),
        "recall_tall": _share(found["tall_right"], found["tall"]),
        "count_right": _share(found["count_right"], found["frames"]),
        "count_of_tall_right": _share(found["count_tall_right"], found["frames"]),
        "empty_frames": found["empty"],
        "empty_frames_right": _share(found["empty_right"], found["empty"]),
    }


def _caviar_boxes(path: Path) -> dict[int, list[tuple[int, int, int, int]]]:
    boxes = {}
    for frame in ElementTree.parse(path).getroot().iter("frame"):
        boxes[int(frame.get("number"))] = [
            (xc - w // 2, yc - h // 2, xc + w - w // 2, yc + h - h // 2)
            for xc, yc, w, h in (
                tuple(int(box.get(k)) for k in ("xc", "yc", "w", "h")) for box in frame.iter("box")
            )
        ]
    return boxes


def two_people(footage: Footage) -> dict:
    counts = Counter(len(seen.people) for _, _, seen in footage.frames(TWO_PEOPLE, rate=5))
    frames = sum(counts.values())
    return {
        "frames": frames,
        "people_counted": {str(n): counts[n] for n in sorted(counts)},
        "two_found": _share(counts[2], frames),
    }


def charades(footage: Footage) -> dict:
    labels = json.loads((footage.root / "checks/stage05_tv/labels.json").read_text())["clips"]
    tv = Counter()
    pairs = []
    light = {True: Counter(), False: Counter()}  # dim or not: frames, with someone found
    for clip in labels.values():
        frames = list(footage.frames(clip["path"], rate=1))
        seen_tv = any(any(o.label == "tv" for o in seen.objects) for _, _, seen in frames)
        tv[(clip["tv_in_objects"], seen_tv)] += 1
        for _, image, seen in frames:
            dim = float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean()) < DIM
            light[dim]["frames"] += 1
            light[dim]["someone"] += bool(seen.people)
        if clip["category"] == "two_person":
            most = max(len(seen.people) for _, _, seen in frames)
            together = sum(len(seen.people) >= 2 for _, _, seen in frames)
            pairs.append({"most_at_once": most, "frames_with_two": _share(together, len(frames))})
    with_tv = tv[(True, True)] + tv[(True, False)]
    without_tv = tv[(False, True)] + tv[(False, False)]
    two_found = sum(p["most_at_once"] >= 2 for p in pairs)
    return {
        "clips": len(labels),
        "tv_clips_found": f"{tv[(True, True)]} of {with_tv}",
        "no_tv_clips_with_tv_found": f"{tv[(False, True)]} of {without_tv}",
        "two_person_clips_with_two_found": f"{two_found} of {len(pairs)}",
        "two_person_frames_with_two": _share(sum(p["frames_with_two"] for p in pairs), len(pairs)),
        "someone_found_in_frames": {
            "dim": _share(light[True]["someone"], light[True]["frames"]),
            "dim_frames": light[True]["frames"],
            "lit": _share(light[False]["someone"], light[False]["frames"]),
            "lit_frames": light[False]["frames"],
        },
    }


def pets(footage: Footage) -> dict:
    labels = json.loads((footage.root / "checks/stage08_pets/labels.json").read_text())["clips"]
    found = Counter()
    for clip in labels.values():
        for time_ms, _, seen in footage.frames(clip["path"], rate=2):
            now = time_ms / 1000
            real = {
                pet["species"]
                for pet in clip["pets"]
                if any(start <= now <= end for _, start, end in pet["states"])
            }
            labels_found = {pet.label for pet in seen.pets}
            if real:
                found["frames"] += 1
                found["found"] += bool(labels_found)
                found["species_right"] += bool(labels_found & real)
                found["species_wrong"] += bool(labels_found - real)
            else:
                found["without"] += 1
                found["found_without"] += bool(labels_found)
    return {
        "clips": len(labels),
        "frames_with_a_pet": found["frames"],
        "pet_found": _share(found["found"], found["frames"]),
        "species_right": _share(found["species_right"], found["frames"]),
        "other_species_too": _share(found["species_wrong"], found["frames"]),
        "frames_without_a_pet": found["without"],
        "pet_found_without": _share(found["found_without"], found["without"]),
    }


def _match(found: list, real: list) -> list:
    """The real boxes that a found box covers, each found box used once, best overlaps first."""
    pairs = sorted(
        ((overlap(a, b), i, j) for i, a in enumerate(found) for j, b in enumerate(real)),
        reverse=True,
    )
    used, matched = set(), []
    for shared, i, j in pairs:
        if shared < OVERLAP:
            break
        if i not in used and real[j] not in matched:
            used.add(i)
            matched.append(real[j])
    return matched


def _share(part: float, whole: float) -> float | None:
    return round(part / whole, 3) if whole else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("footage", type=Path)
    parser.add_argument("--model", default=DEFAULT_DETECTOR)
    parser.add_argument("--size", type=int, help="input size; the model's own by default")
    parser.add_argument("--out", type=Path, help="also write the results here as JSON")
    args = parser.parse_args()

    started = time.perf_counter()
    detector = SceneDetector(args.model, args.size)
    footage = Footage(args.footage.expanduser(), detector)
    results = {
        "detector": args.model,
        "input_size": detector.input_size,
        "min_confidence": detector.min_confidence,
    }
    for name, check in [
        ("caviar", caviar),
        ("two_people", two_people),
        ("charades", charades),
        ("pets", pets),
    ]:
        results[name] = check(footage)
        print(name, json.dumps(results[name]), file=sys.stderr)
    times = sorted(footage.times)
    results["frames"] = len(times)
    results["inference_ms"] = {
        "median": round(statistics.median(times), 1),
        "slowest_5_percent": round(float(np.percentile(times, 95)), 1),
    }
    results["minutes"] = round((time.perf_counter() - started) / 60, 1)
    print(json.dumps(results, indent=1))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
