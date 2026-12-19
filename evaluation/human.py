"""Following people on labelled footage: tracking, occupancy, postures, timers and attribution.

  LD_LIBRARY_PATH=... uv run python evaluation/human.py FOOTAGE --out evaluation/results/human.json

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
"""

import argparse
import json
import statistics
import sys
import time
import xml.etree.ElementTree as ElementTree
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from cvpipeline.device import video_images
from cvpipeline.pose import PoseEstimator
from cvpipeline.posture import LYING, SITTING, STANDING, UNKNOWN, WALKING
from cvpipeline.room import Room, Segment
from cvpipeline.scene import DEFAULT_DETECTOR, Scene, SceneDetector, overlap

MATCH = 0.5  # IoU for a found box to be a real one
TALL = 48  # pixels; CAVIAR also boxes people far down the corridor, a few pixels tall
CAVIAR = [
    ("Rest_InChair.mpg", "ricgt.xml"),
    ("EnterExitCrossingPaths1front.mpg", "feecp1gt.xml"),
    ("EnterExitCrossingPaths2cor.mpg", "ceecp2gt.xml"),
]
# Where the labels leave people out: in the corridor, two people stand at the far end, in view
# throughout, and nobody there is labelled. Boxes whose bottom is above this line are "don't care"
# in the second set of numbers ("far_end_excluded"); the first set counts them as false.
FAR_END = {"EnterExitCrossingPaths2cor.mpg": 60}
CLASSES = (SITTING, STANDING, WALKING, LYING)
STAGE2 = "checks/stage02_sitting"


# Reading footage


class Runner:
    """Plays clips through the scene detector and a Room, as the backend does."""

    def __init__(self, root: Path, rate: float, pose: bool):
        self.root, self.rate = root, rate
        self.detector = SceneDetector(DEFAULT_DETECTOR)
        self.poses = PoseEstimator() if pose else None
        self.timings = defaultdict(list)

    def play(self, path: str):
        """Every frame's time, observation and view, then the stored records, by kind."""
        scene = Scene(self.detector, "evaluation", source="video")
        room = Room(path, self.poses)
        played, records = [], []
        for time_ms, image in video_images(self.root / path, self.rate):
            seen = scene.observe(image, time_ms)
            update = room.observe(seen, image)
            records += update.records
            played.append((seen.timestamp_ms, seen, update.view))
            self.timings["inference_ms"].append(seen.inference_ms)
            for name in ("tracking_ms", "pose_ms"):
                self.timings[name].append(update.view["metrics"][name])
        records += room.close().records
        stored = defaultdict(dict)
        for record in records:
            stored[type(record).__name__][record.id] = record
        return played, stored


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


def tracking(runner: Runner) -> dict:
    found = {"clips": {}}
    totals = defaultdict(list)
    for video, labels in CAVIAR:
        truth = caviar_truth(runner.root / "videos/caviar" / labels)
        played, _ = runner.play(f"videos/caviar/{video}")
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
    return {"tp": tp, "fp": fp, "fn": fn, "count_right": count_right, "frames": len(frames)}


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
                if key not in ("mota", "idf1", "hota"):
                    total[key] += value
            if key == "_sums":
                total.update(value)
    total = dict(total)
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


def postures(runner: Runner, limit: int | None) -> dict:
    labels = json.loads((runner.root / STAGE2 / "gmdcsa24_labels.json").read_text())["clips"]
    clips = [(f"gmdcsa24/{name}", c["path"], gmdcsa24_truth(c)) for name, c in labels.items()]
    stage2 = json.loads((runner.root / STAGE2 / "labels.json").read_text())
    paths = json.loads((runner.root / STAGE2 / "clips.json").read_text())
    clips += [
        (f"stage2/{name}", paths[name]["path"], stage2_truth(c))
        for name, c in stage2.items()
        if name != "_note"
    ]
    results = {}
    for name, path, truth in clips[:limit]:
        if not (runner.root / path).exists():
            results[name] = {"missing": True}
            continue
        played, stored = runner.play(path)
        results[name] = _score_postures(played, stored, truth, runner.rate)
        print(name, results[name]["confusion"], file=sys.stderr, flush=True)
    return {"clips": results, "total": _posture_totals(results)}


def _score_postures(played, stored, truth, rate) -> dict:
    confusion = Counter()
    for (time_ms, _, view), lasts in zip(played, durations(played, rate), strict=True):
        real = next((s for s, a, b in truth if a <= time_ms / 1000 < b), None)
        if real is None:
            continue
        expected = LYING if real == "floor" else real
        seen = [t["posture"]["state"] for t in view["tracks"] if t["observed"]]
        if not seen:
            guess = "nobody"
        elif expected in seen:
            guess = expected  # someone in view is doing it; with several people, any counts
        else:
            biggest = max(
                (t for t in view["tracks"] if t["observed"]), key=lambda t: _area(t["bbox"])
            )
            guess = biggest["posture"]["state"]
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
    return {"confusion": dict(confusion), "durations": timing}


def _posture_totals(results: dict) -> dict:
    confusion, timing = Counter(), defaultdict(Counter)
    delays = defaultdict(list)
    for result in results.values():
        confusion.update(result.get("confusion", {}))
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
    f1s = [c["f1"] or 0 for c in per_class.values()]
    return {
        "per_class": per_class,
        "macro_f1": round(statistics.fmean(f1s), 3),
        "unknown_share": _ratio(unknown, total),
        "nobody_share": _ratio(nobody, total),
        "labelled_seconds": round(total, 1),
        "confusion_seconds": {k: round(v, 1) for k, v in sorted(confusion.items())},
    }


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
    args = parser.parse_args()
    for reserved in ("stage8-holdout", "stage9-holdout", "stage5-charades"):
        assert reserved not in str(args.footage)
    started = time.perf_counter()
    runner = Runner(args.footage, args.rate, pose=True)
    found = {"rate": args.rate, "detector": DEFAULT_DETECTOR}
    for part in args.only.split(","):
        if part == "tracking":
            found["tracking"] = tracking(runner)
        elif part == "posture":
            found["posture"] = postures(runner, args.limit)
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
    args.out.write_text(json.dumps(found, indent=2) + "\n")
    totals = {k: v.get("total", v) if isinstance(v, dict) else v for k, v in found.items()}
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
