"""Phase 9D.1 against Phase 9D: which objects are recognised, on the same photos and frames.

  uv run python evaluation/objects_compare.py photos COCO OUT.npz [--detector dfine_n]
  uv run python evaluation/objects_compare.py scores COCO OUT.npz...
  uv run python evaluation/objects_compare.py clips FOLDER OUT.json [--set dev] [--ways BCDE]
  uv run python evaluation/objects_compare.py table OUT.json...

`photos` and `clips` can be split: `--part 0 --of 4` and so on, each with its own OUT.

`photos` keeps what a detector makes of the labelled photos of COCO's val2017 that have one of the
kinds followed in them, and `scores` says how many of those it finds, and how much of what it finds
is right, for each limit. A photo is one look: this says what the detector knows, not what the
program shows.

`clips` runs the program on the videos of `objects_clips.json`, FOLDER/ID.mp4, at 4 frames a second
as a laptop manages, once for each of `WAYS`. What counts is what somebody at the page would be
shown: the things followed, and what was found of kinds that aren't. `--ways A` is for the program
as it was before, which showed all that the detector was sure of besides: run it with that version's
`src` first in PYTHONPATH.

The kinds that are there were labelled by eye and only as a list, so where a thing is isn't
checked. These are stock videos, sharp and well lit; a webcam is neither.
"""

import argparse
import json
import resource
import time
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import takewhile
from pathlib import Path

import cv2
import numpy as np
from actions import frames
from actions_compare import Remembering

from cvpipeline import closer, interactions, objects, scene
from cvpipeline.fusion import Paths
from cvpipeline.hands import HandReader
from cvpipeline.pose import PoseEstimator
from cvpipeline.room import Room

HERE = Path(__file__).parent
KINDS = {
    "cell phone": "phone", "mouse": "mouse", "keyboard": "keyboard", "clock": "clock", "cup": "cup",
    "bottle": "bottle", "wine glass": "glass", "handbag": "handbag", "backpack": "backpack",
    "suitcase": "suitcase", "remote": "remote", "laptop": "laptop", "book": "book",
    "scissors": "scissors", "toothbrush": "toothbrush", "spoon": "spoon", "fork": "fork",
    "bowl": "bowl",
}  # fmt: skip
LIMITS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.55)
WAYS = {  # whether each kind has its own limit, and whether anything is looked at closer
    "A 9D": None,
    "B kinds": (False, False),
    "C limits": (True, False),
    "D closer": (False, True),
    "E all": (True, True),
}
NEW = ("mouse", "keyboard", "clock", "handbag", "suitcase", "scissors", "toothbrush", "spoon",
       "fork", "bowl")  # fmt: skip
FPS, SECONDS = 4, 8


# Photos


def labels(coco: Path) -> tuple[dict, dict]:
    told = json.loads((coco / "annotations" / "instances_val2017.json").read_text())
    names = {c["id"]: c["name"] for c in told["categories"]}
    there = defaultdict(list)
    for a in told["annotations"]:
        x, y, w, h = a["bbox"]
        there[a["image_id"]].append((names[a["category_id"]], (x, y, x + w, y + h), a["iscrowd"]))
    return there, {i["id"]: i["file_name"] for i in told["images"]}


def photos(coco: Path, out: Path, name: str, part: int, of: int) -> None:
    cv2.setNumThreads(4)
    there, files = labels(coco)
    wanted = sorted(i for i, seen in there.items() if any(s[0] in KINDS for s in seen))
    detector, kept, took = scene.SceneDetector(name), {}, []
    columns = [scene.LABELS.index(label) for label in KINDS]
    for number in wanted[part::of]:
        image = cv2.imread(str(coco / "val2017" / files[number]))
        if image is None:
            continue
        began = time.perf_counter()
        detector._net.setInput(scene._stretch(image, detector.input_size))
        logits, boxes = detector._net.forward(["logits", "pred_boxes"])
        took.append(time.perf_counter() - began)
        height, width = image.shape[:2]
        scores = 1 / (1 + np.exp(-logits[0][:, columns]))
        corners = np.concatenate(
            [boxes[0][:, :2] - boxes[0][:, 2:] / 2, boxes[0][:, :2] + boxes[0][:, 2:] / 2], axis=1
        ) * [width, height, width, height]
        rows, kinds = np.nonzero(scores >= LIMITS[0])
        kept[str(number)] = np.column_stack([kinds, scores[rows, kinds], corners[rows]])
    np.savez_compressed(out, **kept)
    print(f"{name}: {len(kept)} photos, {1000 * np.median(took):.0f} ms each")


def scores(coco: Path, parts: list[Path]) -> None:
    there, _ = labels(coco)
    real, right, told = Counter(), Counter(), Counter()
    for part in parts:
        with np.load(part) as kept:
            for number in kept.files:
                rows = kept[number][np.argsort(-kept[number][:, 1])]
                for column, label in enumerate(KINDS):
                    boxes = [
                        box
                        for name, box, crowd in there[int(number)]
                        if name == label and not crowd
                    ]
                    crowds = [
                        box for name, box, crowd in there[int(number)] if name == label and crowd
                    ]
                    real[label] += len(boxes)
                    found, taken = [], set()
                    for _, score, *box in rows[rows[:, 0] == column]:
                        if all(scene.overlap(box, other) <= scene.NMS_OVERLAP for other in found):
                            found.append(box)
                            best = max(
                                (i for i in range(len(boxes)) if i not in taken),
                                key=lambda i, box=box: scene.overlap(box, boxes[i]), default=None,
                            )  # fmt: skip
                            hit = best is not None and scene.overlap(box, boxes[best]) >= 0.5
                            if hit:
                                taken.add(best)
                            elif any(scene.overlap(box, crowd) > 0 for crowd in crowds):
                                continue
                            for limit in LIMITS:
                                if score >= limit:
                                    told[label, limit] += 1
                                    right[label, limit] += hit
    print(f"found / right, %, from {' '.join(f'{limit:7}' for limit in LIMITS)}")
    for label in KINDS:
        line = [
            f"{100 * right[label, k] / max(real[label], 1):3.0f}"
            f"/{100 * right[label, k] / max(told[label, k], 1):3.0f}"
            for k in LIMITS
        ]
        print(f"{label:11}{real[label]:6}        " + " ".join(line))


# Videos


def settings(way: str) -> bool:
    """Set the limits a way goes by. Returns whether it looks closer."""
    if WAYS[way] is None:
        return True
    from cvpipeline import kinds

    own, looks = WAYS[way]
    for name in NEW:
        kinds.KINDS[name] = replace(ORIGINAL[name], start=ORIGINAL[name].start if own else 0.55)
    return looks


def watch(shown: list, detector, hands: HandReader, way: str) -> dict:
    looks = settings(way)
    paths = Paths(closer=looks, video=False)
    pose = PoseEstimator(warm=1)
    engine = interactions.Interactions(hands, paths, closer.CloserLook(detector))
    room, seen = Room(way, pose, interactions=engine), scene.Scene(detector, way, source="video")
    # Before, every box the detector was sure of was shown, also of kinds that are followed
    followed = {} if WAYS[way] is None else objects.TRACKED
    told, count, ids, took, surest = [], 0, {}, [], {}
    for ms, image in shown:
        observation = seen.observe(image, ms)
        began = time.perf_counter()
        view = room.observe(observation, image).view
        took.append(1000 * (time.perf_counter() - began))
        count += view["metrics"].get("closer_looks", 0)
        now = [(t["category"], t["confidence"], t["bbox"])
               for t in view["object_tracks"] if t["observed"]]  # fmt: skip
        now += [(KINDS[d.label], d.confidence, d.bbox) for d in observation.objects
                if d.label in KINDS and d.label not in followed]  # fmt: skip
        now = [claim for claim in now if claim[0] in KINDS.values()]
        told.append(sorted({kind for kind, *_ in now}))
        for kind, sure, box in now:  # where it was surest, to judge what isn't on the list by eye
            if sure > surest.get(kind, (0,))[0]:
                surest[kind] = (round(sure, 2), ms, [round(v) for v in box])
        for t in view["object_tracks"]:
            if t["category"] in KINDS.values():
                ids.setdefault(t.get("track", t["id"]), []).append(t["category"])
    room.close()
    pose.close()
    changes = sum(a != b for names in ids.values() for a, b in zip(names, names[1:], strict=False))
    return {"frames": told, "looks": count, "tracks": [n[-1] for n in ids.values()],
            "changes": changes, "ms": took, "surest": surest}  # fmt: skip


def clips(folder: Path, out: Path, which: str, ways: list, name: str, part: int, of: int) -> None:
    cv2.setNumThreads(3)
    listed = json.loads((HERE / "objects_clips.json").read_text())[which]
    detector, hands, found = Remembering(scene.SceneDetector(name)), HandReader(), []
    for clip in sorted(listed, key=int)[part::of]:
        video = next(iter(folder.rglob(f"{clip}.mp4")), None)
        if video is None:
            print(f"{clip}.mp4 isn't there")
            continue
        shown = list(takewhile(lambda frame: frame[0] < 1000 * SECONDS, frames(str(video), FPS)))
        told = {way: watch(shown, detector, hands, way) for way in ways}
        detector.forget()
        found.append({"clip": clip, "ways": told})
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out.write_text(json.dumps({"clips": found, "memory": memory}) + "\n")


def table(parts: list[Path]) -> None:
    listed = {}
    for clips_of in json.loads((HERE / "objects_clips.json").read_text()).values():
        listed |= clips_of if isinstance(clips_of, dict) else {}
    found = defaultdict(lambda: {"ways": {}})
    for part in parts:
        for clip in json.loads(part.read_text())["clips"]:
            ways = found[clip["clip"]]["ways"] | clip["ways"]
            found[clip["clip"]] = {"perhaps": [], **listed[clip["clip"]], "ways": ways}
    ways = [w for w in WAYS if all(w in clip["ways"] for clip in found.values())]
    print(
        f"{len(found)} clips\n{'':10}  found  within  shown  wrong kinds   wrong, share  renamed"
        "  looks"
    )
    by_kind: dict = {way: defaultdict(lambda: [0, 0, 0, 0.0]) for way in ways}
    for way in ways:
        times, shares, wrong, wrongly, there = [], [], 0, [], 0
        for clip in found.values():
            shown = clip["ways"][way]["frames"]
            for kind in clip["there"]:
                there += 1
                first = next((i for i, now in enumerate(shown) if kind in now), None)
                share = np.mean([kind in now for now in shown])
                shares.append(share)
                row = by_kind[way][kind]
                row[0] += 1
                row[1] += first is not None
                row[3] += share
                if first is not None:
                    times.append(first / FPS)
            others = {k for now in shown for k in now} - {*clip["there"], *clip["perhaps"]}
            wrong += len(others)
            for kind in others:
                by_kind[way][kind][2] += 1
            wrongly.append(np.mean([bool({*now} & others) for now in shown]))
        changes = sum(clip["ways"][way]["changes"] for clip in found.values())
        looks = np.mean([clip["ways"][way]["looks"] / SECONDS for clip in found.values()])
        print(
            f"{way:10}{len(times):4}/{there}{np.median(times):6.1f} s{100 * np.mean(shares):6.0f}%"
            f"{wrong:10}{100 * np.mean(wrongly):14.0f}%{changes:9}{looks:7.1f}/s"
        )
    print("\nby kind: found of there, share of the time shown, clips where it was told wrongly")
    print(f"{'':11}" + "".join(f"{way:>20}" for way in ways))
    for kind in KINDS.values():
        cells = [by_kind[way][kind] for way in ways]
        if any(cell[0] or cell[2] for cell in cells):
            parts = [
                f"{found:>8}/{there}{100 * share / max(there, 1):5.0f}%{wrong:4}"
                for there, found, wrong, share in cells
            ]
            print(f"{kind:11}" + "".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("photos")
    one.add_argument("coco", type=Path)
    one.add_argument("out", type=Path)
    two = commands.add_parser("scores")
    two.add_argument("coco", type=Path)
    two.add_argument("parts", type=Path, nargs="+")
    three = commands.add_parser("clips")
    three.add_argument("folder", type=Path)
    three.add_argument("out", type=Path)
    three.add_argument("--set", default="dev", choices=("dev", "test"))
    three.add_argument("--ways", default="BCDE", help="letters of WAYS")
    for command in (one, three):
        command.add_argument("--detector", default=scene.DEFAULT_DETECTOR)
        command.add_argument("--part", type=int, default=0)
        command.add_argument("--of", type=int, default=1)
    commands.add_parser("table").add_argument("parts", type=Path, nargs="+")
    options = parser.parse_args()
    if options.command == "photos":
        photos(options.coco, options.out, options.detector, options.part, options.of)
    elif options.command == "scores":
        scores(options.coco, options.parts)
    elif options.command == "clips":
        ways = [way for way in WAYS if way[0] in options.ways.upper()]
        clips(options.folder, options.out, options.set, ways, options.detector, options.part,
              options.of)  # fmt: skip
    else:
        table(options.parts)


try:
    from cvpipeline.kinds import KINDS as _KINDS

    ORIGINAL = dict(_KINDS)
except ImportError:  # the program as it was before has no such list
    ORIGINAL = {}

if __name__ == "__main__":
    main()
