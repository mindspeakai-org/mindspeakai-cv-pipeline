"""Following people on labelled footage: tracking, occupancy, postures, timers and attribution.

  uv run python evaluation/human.py FOOTAGE --out evaluation/results/human.json

FOOTAGE is a folder with `videos/` and `checks/` laid out as in the earlier home-monitoring
research, as for scene_videos.py. Only the sets below are read. The held-out sets kept for final
tests (`stage8-holdout`, `stage9-holdout`), the Charades footage and personal recordings never are.
Every threshold was fixed before any of these sets was scored; none was tuned on them.

- tracking: CAVIAR (`videos/caviar`), every person boxed with an identity in every frame, people
  entering, leaving, crossing, and sitting down. CLEAR MOT, IDF1 and a simplified HOTA, against
  the frame-by-frame detections as a baseline. Boxes under TALL pixels are "don't care": a
  detector can't be expected to see them, and finding them is not counted against it.
- occupancy: the same footage, frame by frame: is anyone (TALL) there, against the room's state.
- posture: GMDCSA24 (`videos/stage2-public/gmdcsa24`, labels `checks/stage02_sitting/
  gmdcsa24_labels.json`): 160 clips of four people at home, one camera near eye level. A state is
  scored only where the dataset's own periods and OmniFall's segments agree. Plus the 18 stage 2
  clips (`labels.json`, `clips.json`): people lying under covers, seated, sitting down.
- timers: the two-person sofa clip (`two_person_labels.json`): each person's sitting time, and
  any of it given to the wrong person.
- identity: the stage 3 clips (`checks/stage03_profiles/labels.json`): where hand labels say who
  is where, whether any segment holds two different people. Identity belongs to a segment, so a
  segment holding two people would hand one person's time to another.

Frames are read at --rate a second, each timed by its place in the video, as the dashboard
sends them.

`--split` chooses the development or the held-out footage (PHASE_9A.md, fixed before Phase 9A
changed anything), or Phase 9A.1's fresh test (PHASE_9A_1.md). Development footage may be
looked at clip by clip; the others are run only for chosen, frozen code, and only their totals
are read:

- dev: the sets above, with GMDCSA24 subjects 1 and 2 only.
- test: CAVIAR's five clips in `videos/stage3-15/caviar` (tracking and occupancy), GMDCSA24
  subjects 3 and 4, and MCFD (`videos/stage2-public/mcfd`, labels `checks/stage02_sitting/
  mcfd_labels.json`): one actor in a room filmed by eight cameras near the ceiling, three
  scenarios. Its AVI headers say 120 frames a second; the cameras recorded 30.
- fresh: postures only, CAUCAFall (`videos/caucafall`, labels `videos/stage2-public/omnifall/
  labels/caucafall.csv`): ten people in one room, one camera, 100 clips, labelled by OmniFall
  alone.
- own: postures only, on footage of your own. FOOTAGE is a folder with the videos and a
  `labels.csv` with a row per labelled span: `video,start,end,posture,person,room`. `video` is
  the path from that folder, `start` and `end` are seconds, `posture` is standing, sitting,
  walking, lying or bending (leave out time that is none of them, or unclear), and `person` and
  `room` name who and where (any names; they keep validation from mixing people). Its frames
  can be written with --frames, as development footage's: keep footage for a final test in a
  separate folder, and never write its frames.

`--detector model@size`, `--min-confidence` and `--override module.NAME=value` (a JSON value,
repeatable) run another configuration for comparisons; all of them are recorded in the output.
An override replaces a module's constant where it is read, e.g. `cvpipeline.room.POSE_SLOW`.

Postures are also scored by scenario, and "supported" means footage from a fixed household
camera that can see the whole body (GMDCSA24 and MCFD); the stage 2 clips, chosen to be hard for
pose (covers, close-ups), are reported apart. Both are fixed by the footage, not by its results.
"""

import argparse
import csv
import gzip
import importlib
import json
import os
import statistics
import sys
import time
import xml.etree.ElementTree as ElementTree
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import cvpipeline.room
from cvpipeline.device import video_images
from cvpipeline.faces import FaceReader
from cvpipeline.pose import PoseEstimator
from cvpipeline.posture import BENDING, LYING, SITTING, STANDING, UNKNOWN, WALKING
from cvpipeline.room import Room, Segment
from cvpipeline.scene import DEFAULT_DETECTOR, DETECTORS, Scene, SceneDetector, overlap

MATCH = 0.5  # IoU for a found box to be a real one
TALL = 48  # pixels; CAVIAR also boxes people far down the corridor, a few pixels tall
CAVIAR = {
    "dev": [
        ("videos/caviar/Rest_InChair.mpg", "ricgt.xml"),
        ("videos/caviar/EnterExitCrossingPaths1front.mpg", "feecp1gt.xml"),
        ("videos/caviar/EnterExitCrossingPaths2cor.mpg", "ceecp2gt.xml"),
    ],
    "test": [
        ("videos/stage3-15/caviar/caviar_Browse_WhileWaiting1.mpg", "bww1gt.xml"),
        ("videos/stage3-15/caviar/caviar_LeftBag_AtChair.mpg", "lb2gt.xml"),
        ("videos/stage3-15/caviar/caviar_Meet_WalkTogether1.mpg", "mwt1gt.xml"),
        ("videos/stage3-15/caviar/caviar_OneLeaveShopReenter1cor.mpg", "colsr1gt.xml"),
        ("videos/stage3-15/caviar/caviar_OneStopEnter1cor.mpg", "cose1gt.xml"),
    ],
}
GMDCSA24_SUBJECTS = {"dev": ("Subject_1", "Subject_2"), "test": ("Subject_3", "Subject_4")}
# Where the labels leave people out: in the corridor, two people stand at the far end, in view
# throughout, and nobody there is labelled. Boxes whose bottom is above this line are "don't care"
# in the second set of numbers ("far_end_excluded"); the first set counts them as false.
FAR_END = {"EnterExitCrossingPaths2cor.mpg": 60}
# Scored where labelled: macro F1 averages only the classes with labelled time, and no research
# set labels bending, so it is scored only on footage of your own (--split own).
CLASSES = (SITTING, STANDING, WALKING, LYING, BENDING)
STAGE2 = "checks/stage02_sitting"
# Scenario groups from a household camera seeing the whole body
SUPPORTED = ("gmdcsa24", "mcfd", "caucafall")


# Reading footage


def group_of(clip: str) -> str:
    """The person a clip shows, for validation by person: gmdcsa24/Subject_1, stage2/<clip>
    (each stage 2 clip has different people), or own/<person>."""
    return "/".join(clip.split("/")[:2])


def fold_name(group: str) -> str:
    return group.replace("/", "__") + ".json"


class Runner:
    """Plays clips through the scene detector and a Room, as the backend does."""

    def __init__(
        self,
        root: Path,
        rate: float,
        pose: bool,
        detector: SceneDetector | None = None,
        inside: bool = False,
        folds: Path | None = None,
    ):
        """With `inside`, each frame's view also carries, under `_inside`, every person's latest
        reading before smoothing, and their body points on frames where a pose was read. With
        `folds`, each posture clip is read with the learned model trained without its person
        (posture_learning.py --save-folds), and other clips with the one trained on everyone."""
        self.root, self.rate, self.inside, self.folds = root, rate, inside, folds
        self.detector = detector or SceneDetector(DEFAULT_DETECTOR)
        self.poses = PoseEstimator() if pose else None
        self.faces = FaceReader()  # as the backend has: faces can show a box to be a person
        self.timings = defaultdict(list)

    def play(self, path: str, fps: float | None = None, clip: str | None = None):
        """Every frame's time, observation and view, then the stored records, by kind."""
        scene = Scene(self.detector, "evaluation", source="video")
        if self.folds is not None:
            model = self.folds / fold_name(group_of(clip)) if clip else None
            cvpipeline.room.POSTURE_MODEL = str(
                model if model and model.exists() else self.folds / "all.json"
            )
        room = Room(path, self.poses, self.faces)
        played, records = [], []
        posed: dict[int, float] = {}  # track -> watched time of the pose last written out
        for time_ms, image in video_images(self.root / path, self.rate, fps):
            seen = scene.observe(image, time_ms)
            update = room.observe(seen, image)
            if self.inside:
                update.view["_inside"] = _internals(room, posed)
            records += update.records
            played.append((seen.timestamp_ms, seen, update.view))
            self.timings["inference_ms"].append(seen.inference_ms)
            for name in ("tracking_ms", "pose_ms", "face_ms"):
                self.timings[name].append(update.view["metrics"][name])
        records += room.close().records
        stored = defaultdict(dict)
        for record in records:
            stored[type(record).__name__][record.id] = record
        return played, stored


def _internals(room: Room, posed: dict[int, float]) -> dict:
    found = {}
    for track_id, person in room.people.items():
        reading = person.reading
        state = {"reading": [reading.posture, reading.reason, round(reading.evidence, 3)]}
        if person.pose is not None and posed.get(track_id) != person.pose_at:
            posed[track_id] = person.pose_at
            state["points"] = np.round(person.pose.points, 3).tolist()
        found[track_id] = state
    return found


def durations(played: list, rate: float) -> list[float]:
    """Each frame lasts until the next; the last for 1/rate."""
    times = [t for t, _, _ in played]
    return [(b - a) / 1000 for a, b in zip(times, times[1:], strict=False)] + [1 / rate]


# Tracking


def caviar_truth(path: Path) -> dict[int, dict[int, tuple]]:
    truth = {}
    for frame in ElementTree.parse(path).getroot().iter("frame"):
        people = {}
        for person in frame.iter("object"):
            box = person.find("box")
            xc, yc, w, h = (int(box.get(k)) for k in ("xc", "yc", "w", "h"))
            left, top = xc - w // 2, yc - h // 2
            people[int(person.get("id"))] = (left, top, left + w, top + h)
        truth[int(frame.get("number"))] = people
    return truth


def tracking(runner: Runner, split: str) -> dict:
    found = {"clips": {}}
    totals = defaultdict(list)
    for path, labels in CAVIAR[split]:
        video = Path(path).name
        truth = caviar_truth(runner.root / Path(path).parent / labels)
        played, _ = runner.play(path)
        scored, banded = [], []
        far = FAR_END.get(video, -1)
        for time_ms, seen, view in played:
            real = truth.get(round(time_ms * 25 / 1000))
            if real is None:
                continue  # past the labelled frames
            care = {i: b for i, b in real.items() if b[3] - b[1] >= TALL}
            ignore = [b for b in real.values() if b[3] - b[1] < TALL]
            boxes = {t["track_id"]: (tuple(t["bbox"]), t["observed"]) for t in view["tracks"]}
            observed = {i: box for i, (box, seen) in boxes.items() if seen}
            predicted = {i: box for i, (box, seen) in boxes.items() if not seen}
            detections = {i: d.bbox for i, d in enumerate(seen.people)}
            scored.append((care, ignore, observed, predicted, detections, view["room"]))
            if far >= 0:
                band = (0, 0, seen.frame_width, far)  # a box ending in it lies wholly in it
                near = {i: b for i, b in care.items() if b[3] > far}
                left_out = [b for b in care.values() if b[3] <= far] + [band]
                banded.append((near, ignore + left_out, observed, detections))
        result = {
            "frames": len(scored),
            "tracks": _mot([(c, i, o) for c, i, o, _, _, _ in scored]),
            "detections": _detections([(c, i, d) for c, i, _, _, d, _ in scored]),
            "predicted_boxes": _predictions(scored),
            "occupancy": _occupancy(scored),
        }
        if banded:
            result["far_end_excluded"] = {
                "tracks": _mot([(c, i, o) for c, i, o, _ in banded]),
                "detections": _detections([(c, i, d) for c, i, _, d in banded]),
            }
        found["clips"][video] = result
        for part in ("tracks", "detections", "occupancy"):
            totals[part].append(result[part])
    found["total"] = {part: _add(results) for part, results in totals.items()}
    return found


def _mot(frames: list) -> dict:
    """CLEAR MOT, IDF1, fragmentation, MT/ML, recovery and a simplified HOTA."""
    tp = fp = fn = switches = fragments = recovered = gaps = 0
    last: dict[int, int] = {}  # real person: the track last matched to them
    tracked_before: dict[int, bool] = {}
    gt_frames, track_frames, pairs = Counter(), Counter(), Counter()
    matched_frames = Counter()
    for care, ignore, tracks in frames:
        tracks = {t: b for t, b in tracks.items() if not _ignored(b, care, ignore)}
        matches = {}
        for person, track in last.items():  # carry on with the same match while it holds
            if person in care and track in tracks and _iou(care[person], tracks[track]) >= MATCH:
                matches[person] = track
        rest_p = [p for p in care if p not in matches]
        rest_t = [t for t in tracks if t not in matches.values()]
        for person, track in _assign(rest_p, rest_t, care, tracks, MATCH):
            matches[person] = track
        for person in care:
            gt_frames[person] += 1
            for track, box in tracks.items():
                if _iou(care[person], box) >= MATCH:
                    pairs[person, track] += 1
            now = person in matches
            if now:
                matched_frames[person] += 1
                if person in last and last[person] != matches[person]:
                    switches += 1
                if tracked_before.get(person) is False and person in last:
                    gaps += 1
                    recovered += last[person] == matches[person]
                    fragments += 1
                last[person] = matches[person]
            tracked_before[person] = now
        for track in tracks:
            track_frames[track] += 1
        tp += len(matches)
        fn += len(care) - len(matches)
        fp += len(tracks) - len(matches)
    real_total, found_total = sum(gt_frames.values()), sum(track_frames.values())
    idtp = _best_pairing(pairs, gt_frames, track_frames)
    matched_tracks = {t for (_, t) in pairs}
    shares = [matched_frames[p] / n for p, n in gt_frames.items()]
    return {
        "people": len(gt_frames),
        "tracks": len(track_frames),
        "real_boxes": real_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "id_switches": switches,
        "fragmentations": fragments,
        "recovered_same_id": recovered,
        "recoveries": gaps,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "mota": _ratio(real_total - fn - fp - switches, real_total),
        "idf1": _ratio(2 * idtp, real_total + found_total),
        "idtp": idtp,
        "mostly_tracked": sum(s >= 0.8 for s in shares),
        "mostly_lost": sum(s <= 0.2 for s in shares),
        "false_tracks": len(set(track_frames) - matched_tracks),
        "hota": _hota(frames),
        "_sums": {"real_total": real_total, "found_total": found_total},
    }


def _hota(frames: list) -> float | None:
    """HOTA averaged over IoU thresholds 0.05 to 0.95. Simplified: each frame is matched by
    IoU alone, without the official metric's preference for matches that keep associations."""
    scores = []
    for alpha in np.arange(0.05, 0.96, 0.05):
        tp = fn = fp = 0
        pair_tp, gt_count, track_count, matched = Counter(), Counter(), Counter(), []
        for care, ignore, tracks in frames:
            tracks = {t: b for t, b in tracks.items() if not _ignored(b, care, ignore)}
            gt_count.update(list(care))
            track_count.update(list(tracks))
            found = _assign(list(care), list(tracks), care, tracks, alpha)
            for pair in found:
                pair_tp[pair] += 1
            matched += found
            tp += len(found)
            fn += len(care) - len(found)
            fp += len(tracks) - len(found)
        if not tp:
            scores.append(0.0)
            continue
        det = tp / (tp + fn + fp)
        ass = statistics.fmean(
            pair_tp[p, t] / (gt_count[p] + track_count[t] - pair_tp[p, t]) for p, t in matched
        )
        scores.append((det * ass) ** 0.5)
    return round(statistics.fmean(scores), 3) if scores else None


def _detections(frames: list) -> dict:
    """The frame-by-frame baseline: the detector's boxes, with no identities."""
    tp = fp = fn = count_right = 0
    for care, ignore, boxes in frames:
        boxes = {i: b for i, b in boxes.items() if not _ignored(b, care, ignore)}
        found = _assign(list(care), list(boxes), care, boxes, MATCH)
        tp += len(found)
        fn += len(care) - len(found)
        fp += len(boxes) - len(found)
        count_right += len(boxes) == len(care)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "count_right": count_right,
        "frames": len(frames),
    }


def _predictions(scored: list) -> dict:
    """Boxes a lost track predicts while its person is out of sight: right, or not.

    On someone too small to count, a prediction is neither.
    """
    found = Counter()
    for care, ignore, _, predicted, _, _ in scored:
        for box in predicted.values():
            if any(_iou(box, real) >= MATCH for real in care.values()):
                found["right"] += 1
            elif _ignored(box, care, ignore):
                found["on_small_people"] += 1
            else:
                found["wrong"] += 1
    return dict(found)


def _occupancy(scored: list) -> dict:
    """Frame by frame, against anyone labelled at all, and against people TALL or taller.

    The room's state should hold while someone sits still or is hidden for a moment; the
    baseline is whether the detector found anyone in that frame.
    """
    found = Counter()
    for care, ignore, _, _, detections, room in scored:
        state = room["occupancy"]
        found["frames"] += 1
        found["uncertain"] += state == "uncertain"
        for name, present in (("anyone", bool(care or ignore)), ("tall", bool(care))):
            found[f"{name}_present"] += present
            found[f"{name}_room_right"] += state != "uncertain" and (state == "occupied") == present
            found[f"{name}_room_false_occupied"] += state == "occupied" and not present
            found[f"{name}_room_false_empty"] += state == "empty" and present
            found[f"{name}_baseline_right"] += bool(detections) == present
            found[f"{name}_baseline_false_occupied"] += bool(detections) and not present
            found[f"{name}_baseline_false_empty"] += not detections and present
        found["count_right"] += room["followed"] + room["missing"] == len(care) + len(ignore)
        found["baseline_count_right"] += len(detections) == len(care) + len(ignore)
    return dict(found)


def _add(results: list[dict]) -> dict:
    total = Counter()
    for result in results:
        for key, value in result.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                if key not in ("mota", "idf1", "hota", "precision", "recall"):
                    total[key] += value
            if key == "_sums":
                total.update(value)
    total = dict(total)
    if "tp" in total:
        total["precision"] = _ratio(total["tp"], total["tp"] + total["fp"])
        total["recall"] = _ratio(total["tp"], total["tp"] + total["fn"])
    if "real_total" in total:
        total["mota"] = _ratio(
            total["real_total"] - total["fn"] - total["fp"] - total["id_switches"],
            total["real_total"],
        )
        total["idf1"] = _ratio(2 * total["idtp"], total["real_total"] + total["found_total"])
    if "uncertain" in total:
        for name in ("anyone", "tall"):
            for who in ("room", "baseline"):
                right = total[f"{name}_{who}_right"]
                total[f"{name}_{who}_accuracy"] = _ratio(right, total["frames"])
        total["count_accuracy"] = _ratio(total["count_right"], total["frames"])
        total["baseline_count_accuracy"] = _ratio(total["baseline_count_right"], total["frames"])
    return total


# Postures


def gmdcsa24_truth(clip: dict) -> list[tuple[str, float, float]]:
    """Spans where both annotations agree, as (posture, start, end) in seconds."""
    own, omni = defaultdict(list), defaultdict(list)
    for label, a, b in clip["own"]:
        own[label.split(" ")[0]].append((a, b))
    for label, a, b in clip["omnifall"]:
        omni[label].append((a, b))
    seated_omni = omni["sitting"] + ([] if "other_is_not_seated" in clip else omni["other"])
    states = {
        SITTING: _both(own["Sitting"], seated_omni),
        STANDING: _both(own["Standing"], omni["standing"]),
        WALKING: _both(own["Walking"], omni["walk"]),
        LYING: _both(own["Sleeping"], omni["lying"]),
        "floor": _both(own["Falling"] + own["Fall"], omni["fallen"]),
    }
    return [(state, a, b) for state, spans in states.items() for a, b in spans]


def stage2_truth(clip: dict) -> list[tuple[str, float, float]]:
    names = {"seated": SITTING, "standing": STANDING, "lying": LYING}
    return [(names[k], a, b) for k in names for a, b in clip.get(k, [])]


def mcfd_truth(clip: dict) -> list[tuple[str, float, float]]:
    """Where MCFD's own periods and OmniFall's agree. OmniFall has no standing for MCFD: the
    actor's upright time is all `walk`, and MCFD's own says "walking or standing"."""
    own, omni = defaultdict(list), defaultdict(list)
    for label, a, b in clip["mcfd"]:
        own[label].append((a, b))
    for label, a, b in clip["omnifall"]:
        omni[label].append((a, b))
    states = {
        SITTING: _both(own["sitting"], omni["sitting"]),
        WALKING: _both(own["walking or standing"], omni["walk"]),
        LYING: _both(own["lying on a sofa"], omni["lying"]),
        "floor": _both(own["lying on the ground"], omni["fallen"]),
    }
    return [(state, a, b) for state, spans in states.items() for a, b in spans]


CAUCAFALL_LABELS = "videos/stage2-public/omnifall/labels/caucafall.csv"
OMNIFALL_IDS = {"0": WALKING, "4": SITTING, "6": LYING, "8": STANDING, "2": "floor"}


def caucafall_clips(root: Path) -> list[tuple[str, str, str, list, float | None]]:
    """CAUCAFall, scored where OmniFall labels a supported posture (`floor`: fallen)."""
    truth = defaultdict(list)
    with open(root / CAUCAFALL_LABELS) as labels:
        for row in csv.DictReader(labels):
            if row["label"] in OMNIFALL_IDS:
                span = (OMNIFALL_IDS[row["label"]], float(row["start"]), float(row["end"]))
                truth[row["path"].split("/")[-1]].append(span)
    clips = []
    for path in sorted((root / "videos/caucafall").glob("Subject.*/*.avi")):
        kind = "fall" if path.stem.startswith("Fall") else "adl"
        relative = str(path.relative_to(root))
        clips.append(
            (f"caucafall/{path.stem}", f"caucafall/{kind}", relative, truth[path.stem], None)
        )
    return clips


OWN_POSTURES = (STANDING, SITTING, WALKING, LYING, BENDING)


def own_clips(root: Path) -> list[tuple[str, str, str, list, float | None]]:
    """Footage of your own, labelled in `labels.csv` (see --split own)."""
    truth, where = defaultdict(list), {}
    with open(root / "labels.csv", newline="") as labels:
        for line, row in enumerate(csv.DictReader(labels), start=2):
            video, posture = row["video"].strip(), row["posture"].strip().lower()
            start, end = float(row["start"]), float(row["end"])
            person, room = row["person"].strip(), row["room"].strip()
            if posture not in OWN_POSTURES:
                raise ValueError(f"labels.csv line {line}: posture must be one of {OWN_POSTURES}")
            if not 0 <= start < end:
                raise ValueError(f"labels.csv line {line}: start must be before end")
            if not person or not room or "/" in person:
                raise ValueError(f"labels.csv line {line}: name the person (no /) and the room")
            if where.setdefault(video, (person, room)) != (person, room):
                raise ValueError(f"labels.csv line {line}: {video} has another person or room")
            if any(a < end and start < b for _, a, b in truth[video]):
                raise ValueError(f"labels.csv line {line}: overlaps another span of {video}")
            truth[video].append((posture, start, end))
    return [
        (f"own/{where[video][0]}/{video}", f"own/{where[video][1]}", video, spans, None)
        for video, spans in sorted(truth.items())
    ]


def posture_clips(root: Path, split: str) -> list[tuple[str, str, str, list, float | None]]:
    """(name, scenario, path, truth, frame rate to use) for the split's posture footage."""
    if split == "fresh":
        return caucafall_clips(root)
    if split == "own":
        return own_clips(root)
    labels = json.loads((root / STAGE2 / "gmdcsa24_labels.json").read_text())["clips"]
    clips = []
    for name, c in labels.items():
        if name.split("/")[0] in GMDCSA24_SUBJECTS[split]:
            light = "night" if "night" in c.get("recorded", "").lower() else "day"
            clips.append(
                (f"gmdcsa24/{name}", f"gmdcsa24/{light}", c["path"], gmdcsa24_truth(c), None)
            )
    if split == "dev":
        stage2 = json.loads((root / STAGE2 / "labels.json").read_text())
        paths = json.loads((root / STAGE2 / "clips.json").read_text())
        clips += [
            (f"stage2/{name}", "stage2", paths[name]["path"], stage2_truth(c), None)
            for name, c in stage2.items()
            if name != "_note"
        ]
    else:
        mcfd = json.loads((root / STAGE2 / "mcfd_labels.json").read_text())["clips"]
        clips += [
            (f"mcfd/{name}", "mcfd", c["path"], mcfd_truth(c), c["fps"]) for name, c in mcfd.items()
        ]
    return clips


def postures(runner: Runner, split: str, limit: int | None, frames: Path | None = None) -> dict:
    results, groups = {}, defaultdict(dict)
    if frames is not None:
        assert split in ("dev", "own"), "held-out footage is not looked at frame by frame"
        frames = gzip.open(frames, "wt")
    for name, scenario, path, truth, fps in posture_clips(runner.root, split)[:limit]:
        if not (runner.root / path).exists():
            results[name] = {"missing": True}
            continue
        played, stored = runner.play(path, fps, name)
        if frames is not None:
            _write_frames(frames, name, played, truth, runner.rate)
        results[name] = _score_postures(played, stored, truth, runner.rate)
        results[name]["scenario"] = scenario
        groups[scenario][name] = results[name]
        if split in ("dev", "own"):  # final tests are read as totals only
            print(name, results[name]["confusion"], file=sys.stderr, flush=True)
    if frames is not None:
        frames.close()
    supported = {
        name: r for name, r in results.items() if r.get("scenario", "").split("/")[0] in SUPPORTED
    }
    return {
        "clips": results,
        "total": _posture_totals(results),
        "supported": _posture_totals(supported),
        "scenarios": {scenario: _posture_totals(found) for scenario, found in groups.items()},
    }


def _write_frames(out, name: str, played: list, truth: list, rate: float) -> None:
    """One line per frame: the label, and each person shown with their posture and why."""
    for (time_ms, seen, view), lasts in zip(played, durations(played, rate), strict=True):
        real = next((s for s, a, b in truth if a <= time_ms / 1000 < b), None)
        tracks = [
            {
                "id": t["track_id"],
                "observed": t["observed"],
                "bbox": t["bbox"],
                "confidence": t["confidence"],
                "posture": t["posture"],
                "speed": t.get("speed"),
                "verified_by": t.get("verified_by"),
                "pose": t["pose"]["available"],
            }
            for t in view["tracks"]
        ]
        for track in tracks:
            track.update(view.get("_inside", {}).get(track["id"], {}))
        row = {
            "clip": name,
            "t": time_ms / 1000,
            "lasts": round(lasts, 4),
            "label": real,
            "size": [seen.frame_width, seen.frame_height],
            "people": [[d.bbox, d.confidence] for d in seen.people],
            "weak": [[d.bbox, d.confidence] for d in seen.weak_people],
            "objects": [[d.label, d.bbox] for d in seen.objects],
            "tracks": tracks,
            "candidates": view.get("candidates", []),
        }
        out.write(json.dumps(row) + "\n")


def _score_postures(played, stored, truth, rate) -> dict:
    """Second by second against the labels. All of this footage shows one person at a time, so
    every person shown beyond one, anywhere in the clip, is a false person (`extra_people`).

    People are counted twice: as shown live, frame by frame, and as the history kept says,
    from its segments (`history_`). They differ where the history is filled in afterwards: a
    track counted only once shown to be a person is counted from when it was first seen."""
    confusion, people = Counter(), Counter()
    segments = list(stored["Segment"].values())
    for (time_ms, _, view), lasts in zip(played, durations(played, rate), strict=True):
        shown = [t for t in view["tracks"] if t["observed"]]
        extra = max(0, len(shown) - 1) * lasts
        kept = sum(
            1
            for s in segments
            if s.started_at <= time_ms and (s.ended_at is None or time_ms < s.ended_at)
        )
        people["extra_seconds"] += extra
        people["history_extra_seconds"] += max(0, kept - 1) * lasts
        people["clip_seconds"] += lasts
        real = next((s for s, a, b in truth if a <= time_ms / 1000 < b), None)
        if real is None:
            continue
        people["labelled_seconds"] += lasts
        people["found_seconds"] += lasts if shown else 0
        people["history_found_seconds"] += lasts if kept else 0
        people["extra_labelled_seconds"] += extra
        expected = LYING if real == "floor" else real
        seen = [t["posture"]["state"] for t in shown]
        if not seen:
            guess = "nobody"
        elif expected in seen:
            guess = expected  # someone in view is doing it; with several people, any counts
        else:
            guess = max(shown, key=lambda t: _area(t["bbox"]))["posture"]["state"]
        confusion[f"{real}>{guess}"] += round(lasts, 4)
    intervals = list(stored["Interval"].values())
    timing = {}
    for state in CLASSES:
        spans = [(a, b) for s, a, b in truth if (LYING if s == "floor" else s) == state]
        scored = [(a, b) for _, a, b in truth]
        mine = [(i.started_at / 1000, i.ended_at / 1000) for i in intervals if i.posture == state]
        timing[state] = {
            "real": round(_length(spans), 2),
            "counted": round(_overlap_total(mine, scored), 2),  # while some state was labelled
            "right": round(_overlap_total(mine, spans), 2),
            "delays": _delays(mine, spans, played[-1][0] / 1000 if played else 0),
        }
    return {
        "confusion": dict(confusion),
        "durations": timing,
        "people": {k: round(v, 3) for k, v in people.items()},
    }


def _posture_totals(results: dict) -> dict:
    confusion, timing = Counter(), defaultdict(Counter)
    delays = defaultdict(list)
    people = Counter()
    clips_with_extra = 0
    for result in results.values():
        confusion.update(result.get("confusion", {}))
        people.update(result.get("people", {}))
        clips_with_extra += result.get("people", {}).get("extra_seconds", 0) >= 1.0
        for state, found in result.get("durations", {}).items():
            timing[state].update({k: found[k] for k in ("real", "counted", "right")})
            delays[state] += found["delays"]
    real = Counter()
    for key, seconds in confusion.items():
        real[key.split(">")[0]] += seconds
    per_class = {}
    for state in CLASSES:
        expected = (state,) if state != LYING else (LYING, "floor")
        tp = sum(confusion[f"{e}>{state}"] for e in expected)
        guessed = sum(s for k, s in confusion.items() if k.endswith(f">{state}"))
        actual = sum(real[e] for e in expected)
        precision, recall = _ratio(tp, guessed), _ratio(tp, actual)
        f1 = (
            None
            if not precision or not recall
            else round(2 * precision * recall / (precision + recall), 3)
        )
        found = timing[state]
        delay = [d for d in delays[state] if d is not None]
        per_class[state] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "labelled_seconds": round(found["real"], 1),
            "counted_seconds": round(found["counted"], 1),
            "duration_error": _ratio(found["counted"] - found["real"], found["real"]),
            "start_delay_median": round(statistics.median(delay), 2) if delay else None,
            "starts_found": len(delay),
            "starts_missed": len(delays[state]) - len(delay),
        }
    total = sum(real.values())
    unknown = sum(s for k, s in confusion.items() if k.endswith(f">{UNKNOWN}"))
    nobody = sum(s for k, s in confusion.items() if k.endswith(">nobody"))
    f1s = [c["f1"] or 0 for c in per_class.values() if c["labelled_seconds"] > 0]
    found, extra = people["found_seconds"], people["extra_labelled_seconds"]
    return {
        "clips": len(results),
        "per_class": per_class,
        "macro_f1": round(statistics.fmean(f1s), 3) if f1s else None,
        "accuracy": _ratio(sum(s for k, s in confusion.items() if _right(k)), total),
        "unknown_share": _ratio(unknown, total),
        "nobody_share": _ratio(nobody, total),
        # Labelled time given a posture at all, right or wrong
        "coverage": _ratio(total - unknown - nobody, total),
        "accuracy_when_known": _ratio(
            sum(s for k, s in confusion.items() if _right(k)), total - unknown - nobody
        ),
        "labelled_seconds": round(total, 1),
        "confusion_seconds": {k: round(v, 1) for k, v in sorted(confusion.items())},
        # One person at a time in all of this footage: anyone shown beyond one is false
        "person_detection": {
            "recall_seconds": _ratio(found, people["labelled_seconds"]),
            "precision_seconds": _ratio(found, found + extra),
            "extra_person_seconds": round(people["extra_seconds"], 1),
            "extra_person_seconds_per_minute": _ratio(
                60 * people["extra_seconds"], people["clip_seconds"]
            ),
            "clips_with_an_extra_person_for_1s": clips_with_extra,
            "clip_seconds": round(people["clip_seconds"], 1),
            # As the history kept says: someone there while labelled, and anyone beyond one
            "history_recall_seconds": _ratio(
                people["history_found_seconds"], people["labelled_seconds"]
            ),
            "history_extra_person_seconds": round(people["history_extra_seconds"], 1),
        },
    }


def _right(key: str) -> bool:
    real, guess = key.split(">")
    return guess == (LYING if real == "floor" else real)


def _delays(mine, spans, clip_end) -> list[float | None]:
    """For each labelled span that starts after the clip does: how long until it was counted."""
    found = []
    for a, b in spans:
        if a < 0.5:
            continue  # already going on at the start: no change to time
        starts = [max(s, a) for s, e in mine if s < b and e > a]
        found.append(round(min(starts) - a, 2) if starts else None)
    return found


# Timers: two people on a sofa


def timers(runner: Runner) -> dict:
    labels = json.loads((runner.root / STAGE2 / "two_person_labels.json").read_text())
    played, stored = runner.play(labels["clip"]["path"])
    width = played[0][1].frame_width
    side = {}  # (segment, ms): who the box belongs to
    who_by_segment = defaultdict(Counter)
    for (time_ms, _, view), lasts in zip(played, durations(played, runner.rate), strict=True):
        for track in view["tracks"]:
            if not track["observed"]:
                continue
            x1, _, x2, _ = track["bbox"]
            person = "A" if (x1 + x2) / 2 < 0.45 * width else "B"
            side[track["segment_id"], time_ms] = person
            who_by_segment[track["segment_id"]][person] += lasts
    owner = {s: c.most_common(1)[0][0] for s, c in who_by_segment.items()}
    sitting, wrong = Counter(), 0.0
    for interval in stored["Interval"].values():
        if interval.posture != SITTING:
            continue
        person = owner.get(interval.segment_id)
        sitting[person] += (interval.ended_at - interval.started_at) / 1000
        for (segment, time_ms), there in side.items():
            during = interval.started_at <= time_ms < interval.ended_at
            if segment == interval.segment_id and during:
                wrong += (there != person) / runner.rate
    found = {}
    for person, labelled in labels["people"].items():
        real = _length(labelled["seated"])
        found[person] = {
            "seated_seconds": round(real, 2),
            "sitting_seconds": round(sitting[person], 2),
            "error": _ratio(sitting[person] - real, real),
        }
    return {
        "people": found,
        "segments": {s: dict(c) for s, c in who_by_segment.items()},
        "sitting_on_someone_elses_box_seconds": round(wrong, 2),
    }


# Identity: who is where


def identity(runner: Runner) -> dict:
    labels = json.loads((runner.root / "checks/stage03_profiles/labels.json").read_text())
    results = {}
    for name, clip in labels["clips"].items():
        if not (runner.root / clip["path"]).exists():
            results[name] = {"missing": True}
            continue
        played, stored = runner.play(clip["path"])
        holds = defaultdict(Counter)  # segment: seconds of each person's boxes
        scored = 0.0
        for (time_ms, _, view), lasts in zip(played, durations(played, runner.rate), strict=True):
            t = time_ms / 1000
            order = next((who for a, b, who in clip["order"] if a <= t < b), None)
            kept = [tr for tr in view["tracks"] if tr["observed"]]
            if order is None or len(kept) != len(order):
                continue
            by_x = clip["order_by"] == "x"
            kept.sort(key=lambda tr: tr["bbox"][0] + tr["bbox"][2] if by_x else tr["bbox"][1])
            for track, person in zip(kept, order, strict=True):
                holds[track["segment_id"]][person] += lasts
            scored += lasts
        segments: dict[str, Segment] = stored["Segment"]
        mixed = {s: dict(c) for s, c in holds.items() if len(c) > 1}
        per_person = defaultdict(Counter)
        for segment, people in holds.items():
            for person, seconds in people.items():
                per_person[person][segment] += seconds
        results[name] = {
            "scored_seconds": round(scored, 2),
            "segments": len(holds),
            "mixed_segments": len(mixed),
            "mixed_seconds": round(
                sum(sum(c.values()) - max(c.values()) for c in mixed.values()), 2
            ),
            "unreliable_seconds": round(
                sum(sum(c.values()) for s, c in holds.items() if not segments[s].reliable), 2
            ),
            "largest_segment_share": {
                person: _ratio(max(c.values()), sum(c.values())) for person, c in per_person.items()
            },
        }
        print(name, results[name], file=sys.stderr, flush=True)
    totals = Counter()
    for result in results.values():
        for key in ("scored_seconds", "segments", "mixed_segments", "mixed_seconds"):
            totals[key] += result.get(key, 0)
    return {"clips": results, "total": dict(totals)}


# Geometry and counting


def _iou(a, b) -> float:
    return overlap(a, b)


def _area(box) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _ignored(box, care, ignore) -> bool:
    """A found box on a "don't care" person, and on nobody who counts."""
    if any(_iou(box, real) >= MATCH for real in care.values()):
        return False
    return any(
        _iou(box, small) >= MATCH or _inside(small, box) >= 0.7 or _inside(box, small) >= 0.7
        for small in ignore
    )


def _inside(inner, outer) -> float:
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return max(0, x2 - x1) * max(0, y2 - y1) / max(_area(inner), 1)


def _assign(people, tracks, care, found, threshold):
    if not people or not tracks:
        return []
    scores = np.array([[_iou(care[p], found[t]) for t in tracks] for p in people])
    rows, cols = linear_sum_assignment(-scores)
    pairs = zip(rows, cols, strict=True)
    return [(people[r], tracks[c]) for r, c in pairs if scores[r, c] >= threshold]


def _best_pairing(pairs: Counter, gt_frames: Counter, track_frames: Counter) -> int:
    people, tracks = list(gt_frames), list(track_frames)
    if not people or not tracks:
        return 0
    together = np.array([[pairs[p, t] for t in tracks] for p in people])
    rows, cols = linear_sum_assignment(-together)
    return int(together[rows, cols].sum())


def _both(a: list, b: list) -> list[tuple[float, float]]:
    """Where both lists of spans agree."""
    found = []
    for s1, e1 in _union(a):
        for s2, e2 in _union(b):
            if min(e1, e2) > max(s1, s2):
                found.append((max(s1, s2), min(e1, e2)))
    return found


def _union(spans) -> list[tuple[float, float]]:
    joined = []
    for a, b in sorted(spans):
        if joined and a <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], b))
        else:
            joined.append((a, b))
    return joined


def _length(spans) -> float:
    return sum(b - a for a, b in _union(spans))


def _overlap_total(mine, theirs) -> float:
    return sum(max(0.0, min(b, d) - max(a, c)) for a, b in _union(mine) for c, d in _union(theirs))


def _ratio(part, whole) -> float | None:
    return round(part / whole, 3) if whole else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("footage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="tracking,posture,timers,identity")
    parser.add_argument("--rate", type=float, default=10.0, help="frames a second, as sent")
    parser.add_argument("--limit", type=int, help="score only the first clips of each set")
    parser.add_argument("--split", choices=("dev", "test", "fresh", "own"), default="dev")
    parser.add_argument("--frames", type=Path, help="write each posture frame here (dev only)")
    parser.add_argument("--detector", default=f"{DEFAULT_DETECTOR}@{DETECTORS[DEFAULT_DETECTOR]}")
    parser.add_argument("--min-confidence", type=float, help="the detector's, if not its own")
    parser.add_argument("--override", action="append", default=[], help="module.NAME=json")
    parser.add_argument(
        "--posture-folds",
        type=Path,
        help="learned posture models per left-out person (posture_learning.py --save-folds)",
    )
    parser.add_argument(
        "--threads", type=int, help="OpenCV's threads (it ignores OMP_NUM_THREADS); all if unset"
    )
    args = parser.parse_args()
    if args.threads:
        cv2.setNumThreads(args.threads)
    for reserved in ("stage8-holdout", "stage9-holdout", "stage5-charades"):
        assert reserved not in str(args.footage)
    started = time.perf_counter()
    overrides = dict(_override(o) for o in args.override)
    model, _, size = args.detector.partition("@")
    detector = SceneDetector(model, int(size) if size else None)
    if args.min_confidence is not None:
        detector.min_confidence = args.min_confidence
    runner = Runner(
        args.footage, args.rate, True, detector, args.frames is not None, args.posture_folds
    )
    found = {
        "rate": args.rate,
        "detector": {
            "model": detector.model,
            "input_size": detector.input_size,
            "min_confidence": detector.min_confidence,
        },
        "overrides": overrides,
        "posture_folds": str(args.posture_folds) if args.posture_folds else None,
        "split": args.split,
        "load_at_start": " ".join(f"{v:.2f}" for v in os.getloadavg()),
    }
    if args.split in ("fresh", "own"):
        args.only = "posture"  # posture labels only
    for part in args.only.split(","):
        if part == "tracking":
            found["tracking"] = tracking(runner, args.split)
        elif part == "posture":
            found["posture"] = postures(runner, args.split, args.limit, args.frames)
        elif part in ("timers", "identity") and args.split == "test":
            continue  # development footage only
        elif part == "timers":
            found["timers"] = timers(runner)
        elif part == "identity":
            found["identity"] = identity(runner)
        else:
            parser.error(f"Unknown part {part}")
    found["speed"] = {
        name: {
            "median": round(statistics.median(values), 2),
            "p95": round(float(np.percentile(values, 95)), 2),
        }
        for name, values in runner.timings.items()
        if values
    }
    found["seconds"] = round(time.perf_counter() - started, 1)
    found["load_at_end"] = " ".join(f"{v:.2f}" for v in os.getloadavg())
    args.out.write_text(json.dumps(found, indent=2) + "\n")
    totals = {k: v.get("total", v) if isinstance(v, dict) else v for k, v in found.items()}
    print(json.dumps(totals, indent=2))


def _override(text: str) -> tuple[str, object]:
    """Set `module.NAME` to a JSON value, where the module reads it. Returns what was set."""
    name, _, value = text.partition("=")
    module, _, constant = name.rpartition(".")
    target = importlib.import_module(module)
    assert hasattr(target, constant), f"{module} has no {constant}"
    setattr(target, constant, json.loads(value))
    return name, json.loads(value)


if __name__ == "__main__":
    main()
