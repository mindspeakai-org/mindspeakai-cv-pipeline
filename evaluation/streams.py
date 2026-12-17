"""Recognition in continuous video, through the product's LiveRecognizer.

Two kinds of stream, which must not be confused:

    joined    held-out HMDB51 clips played back to back (about five minutes a stream), in random
              order, with no pause between them. Every clip is used, usable or not, as a live
              camera would see it. The cuts are harsher than life (another person and camera from
              one frame to the next) and every clip is an action or obviously not one, so this
              checks the live decision rules; it is not footage of real life.
    charades  genuine untrimmed recordings of people at home (charades.py), each played as one
              stream with its own recognizer. Only used for testing.

An activity counts as found if an announcement names it while it happens or within LAG seconds
after (the window still holds it). An announcement that overlaps no occurrence of the activity it
names is a false alarm, or a wrong activity if it overlaps another activity.

    uv run python evaluation/streams.py CACHE --part dev --methods baseline
"""

import argparse
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import benchmark
import conditions
import hmdb
import numpy as np
from hmdb import ACTIVITIES, Clip

import cvpipeline.live as live_module
from cvpipeline.extract import Frame
from cvpipeline.features import Track
from cvpipeline.live import ACTIVITY, LiveRecognizer

STREAM_SECONDS = 300
LAG = 1.0  # seconds after an activity ends in which naming it still counts


@dataclass
class Segment:
    """A stretch of a stream with a known truth: an activity, or other movement."""

    label: str  # the activity, or "other"
    source: str  # resampled together for confidence intervals
    stream: int
    start: float
    end: float


@dataclass
class Episode:
    label: str
    stream: int
    start: float
    end: float


@contextmanager
def recognising_with(method: benchmark.Method, rules: dict[str, float] | None = None):
    """LiveRecognizer describes movement with features.latest; swap in the method's own, and
    optionally other decision rules (INTERVAL, VOTES, START_VOTES, KEEP_VOTES)."""
    changes = {"latest": method.latest, **(rules or {})}
    original = {name: getattr(live_module, name) for name in changes}
    for name, value in changes.items():
        setattr(live_module, name, value)
    try:
        yield
    finally:
        for name, value in original.items():
            setattr(live_module, name, value)


def play(model, track: Track, stream: int, end: float) -> tuple[list[Episode], list[float]]:
    """Feed one stream of landmarks to a fresh recognizer: what it announced, and how long each
    decision took."""
    recognizer = LiveRecognizer(model)
    episodes, costs = [], []
    current: Episode | None = None
    for i, seconds in enumerate(track.times):
        frame = Frame(track.pose[i], np.full((33, 3), np.nan), track.hands[i], 1)
        ticking = seconds >= recognizer.next_at
        started = time.perf_counter()
        state = recognizer.add(frame, float(seconds), track.aspect)
        if ticking:
            costs.append(time.perf_counter() - started)
        said = state.activity if state.status == ACTIVITY else None
        if current and said != current.label:
            current.end = float(seconds)
            current = None
        if said and current is None:
            current = Episode(said, stream, float(seconds), float(seconds))
            episodes.append(current)
    if current:
        current.end = end
    return episodes, costs


def joined(clips: list[Clip], condition: str) -> tuple[Track, list[tuple[Clip, float, float]]]:
    """Clips end to end as one track, and where each sits."""
    parts, placed, offset = [], [], 0.0
    for clip in clips:
        landmarks = clip.landmarks()
        if not landmarks.frames:
            continue
        track = conditions.apply(condition, landmarks)
        times = track.times - track.times[0] + offset
        # Each clip keeps its own picture shape: scale x so the stream can use one aspect.
        pose, hands = track.pose.copy(), track.hands.copy()
        pose[:, :, 0] *= track.aspect
        hands[:, :, :, 0] *= track.aspect
        parts.append((times, pose, hands))
        # Downsampling keeps the source duration, including the final frame.
        duration = landmarks.duration
        if condition.startswith("speed"):
            duration /= float(condition[5:])
        placed.append((clip, offset, offset + duration))
        offset += duration
    if not parts:
        return Track(np.empty(0), np.empty((0, 33, 4)), np.empty((0, 2, 21, 3)), 1.0), []
    times = np.concatenate([p[0] for p in parts])
    pose = np.concatenate([p[1] for p in parts])
    hands = np.concatenate([p[2] for p in parts])
    return Track(times, pose, hands, 1.0), placed


def score(segments: list[Segment], episodes: list[Episode], activities: list[str]) -> dict:
    """Half-open intervals. Each announcement belongs to one record for counting."""

    def overlaps(e: Episode, s: Segment) -> bool:
        return e.stream == s.stream and e.start <= s.end + LAG and e.end > s.start

    # Overlapping annotations count as separate activities, but each second
    # contributes only once to the duration of the recording.
    segments = sorted(segments, key=lambda s: (s.stream, s.start))
    records = []
    ends = {}
    for s in segments:
        if s.end < s.start:
            raise ValueError(f"Invalid segment: {s}")
        start = max(s.start, ends.get(s.stream, s.start))
        ends[s.stream] = max(start, s.end)
        record = {
            "label": s.label,
            "source": s.source,
            "seconds": max(0.0, s.end - start),
            "false_alarms": 0,
            "wrong_activity": 0,
            "correct_announcements": 0,
        }
        if s.label in activities:
            own = [e for e in episodes if overlaps(e, s) and e.label == s.label]
            first = min((max(e.start, s.start) for e in own), default=None)
            covered = 0.0
            cursor = s.start
            for e in sorted(own, key=lambda e: e.start):
                covered += max(0.0, min(e.end, s.end) - max(e.start, cursor))
                cursor = max(cursor, e.end)
            record |= {
                "found": bool(own),
                "latency": None if first is None else max(first - s.start, 0.0),
                "pieces": len(own),  # 1 is steady; more means the announcement flickered
                "coverage": min(1.0, covered / (s.end - first))
                if first is not None and first < s.end
                else 0.0,
            }
        records.append(record)
    for episode in episodes:
        same = [i for i, s in enumerate(segments) if s.stream == episode.stream]
        matches = [
            i for i in same if segments[i].label in activities and overlaps(episode, segments[i])
        ]
        correct = [i for i in matches if segments[i].label == episode.label]
        if correct:
            records[correct[0]]["correct_announcements"] += 1
        elif matches:
            records[matches[0]]["wrong_activity"] += 1
        else:
            # Prefer the segment starting at a shared boundary. Older inputs
            # can use the last frame timestamp as an inclusive endpoint.
            owner = next(
                (i for i in same if segments[i].start <= episode.start < segments[i].end), None
            )
            if owner is None:
                owner = next((i for i in same if segments[i].end == episode.start), None)
            if owner is None:
                raise ValueError(f"Announcement outside labelled stream: {episode}")
            records[owner]["false_alarms"] += 1
    return {"records": records, "summary": summarise(records, activities)}


def summarise(records: list[dict], activities: list[str]) -> dict:
    wanted = [r for r in records if r["label"] in activities]
    other_hours = sum(r["seconds"] for r in records if r["label"] not in activities) / 3600
    hours = sum(r["seconds"] for r in records) / 3600
    found = [r for r in wanted if r["found"]]
    per_class = {
        name: {
            "segments": sum(r["label"] == name for r in wanted),
            "recall": float(np.mean([r["found"] for r in wanted if r["label"] == name] or [0])),
        }
        for name in activities
    }
    false_alarms = sum(r["false_alarms"] for r in records)
    wrong = sum(r["wrong_activity"] for r in records)
    correct = sum(r.get("correct_announcements", int(r.get("found", False))) for r in records)
    announced = correct + false_alarms + wrong
    return {
        "hours": hours,
        "other_hours": other_hours,
        "activity_segments": len(wanted),
        "found": len(found),
        "missed": len(wanted) - len(found),
        "event_recall": len(found) / len(wanted) if wanted else 0.0,
        "per_class": per_class,
        "false_alarms": false_alarms,
        "false_alarms_per_hour": false_alarms / other_hours if other_hours else 0.0,
        "wrong_activity": wrong,
        "share_of_announcements_right": correct / announced if announced else None,
        "median_latency": float(np.median([r["latency"] for r in found])) if found else None,
        "pieces_per_found": float(np.mean([r["pieces"] for r in found])) if found else None,
        "coverage_after_first": float(np.mean([r["coverage"] for r in found])) if found else None,
    }


def run(
    clips: list[Clip],
    method: benchmark.Method,
    activities: list[str],
    condition: str,
    part: str,
    rules: dict[str, float] | None = None,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    segments, episodes, costs = [], [], []
    stream = 0
    with recognising_with(method, rules):
        for test, model, _ in benchmark.models(clips, method, activities, part):
            test = list(test)
            rng.shuffle(test)
            groups, length = [[]], 0.0
            for clip in test:
                groups[-1].append(clip)
                length += clip_seconds(clip)
                if length >= STREAM_SECONDS:
                    groups.append([])
                    length = 0.0
            for group in filter(None, groups):
                track, placed = joined(group, condition)
                if not placed:
                    continue
                found, spent = play(model, track, stream, placed[-1][2])
                episodes += found
                costs += spent
                segments += [
                    Segment(c.label if c.label in activities else "other", c.source, stream, a, b)
                    for c, a, b in placed
                ]
                stream += 1
    if not costs:
        raise ValueError("No stream frames available for evaluation")
    scored = score(segments, episodes, activities)
    return {
        "kind": "joined",
        "method": method.name,
        "part": part,
        "condition": condition,
        "activities": activities,
        "rules": rules,
        "decision_ms": {
            "median": float(np.median(costs) * 1000),
            "p95": float(np.percentile(costs, 95) * 1000),
        },
        **scored,
    }


def clip_seconds(clip: Clip) -> float:
    with np.load(clip.folder / "landmarks.npz") as data:
        return len(data["pose"]) / float(data["fps"])


def parse_rules(text: str) -> dict:
    return {
        name: float(value) if name == "INTERVAL" else int(value)
        for name, value in (rule.split("=") for rule in text.split(",") if rule)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--part", choices=["dev", "test"], required=True)
    parser.add_argument("--methods", default="baseline")
    parser.add_argument("--activities", default=",".join(ACTIVITIES))
    parser.add_argument("--conditions", default="full")
    parser.add_argument("--rules", default="", help="e.g. START_VOTES=3,KEEP_VOTES=2")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()

    clips = hmdb.load(args.cache)
    rules = parse_rules(args.rules)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.methods.split(","):
        for condition in args.conditions.split(","):
            result = run(
                clips,
                benchmark.method(name),
                args.activities.split(","),
                condition,
                args.part,
                rules,
            )
            tag = "-" + args.rules.replace("=", "").replace(",", "-") if rules else ""
            path = args.out / f"streams-{args.part}-{result['method']}-{condition}{tag}.json"
            path.write_text(json.dumps(result))
            s = result["summary"]
            print(
                f"{result['method']} {condition}{tag}: recall {s['event_recall']:.3f}"
                f" ({s['found']}/{s['activity_segments']})"
                f"  false alarms/h {s['false_alarms_per_hour']:.1f}"
                f"  wrong {s['wrong_activity']}  latency {s['median_latency']}"
                f"  pieces {s['pieces_per_found']}"
                f"  decision {result['decision_ms']['median']:.1f} ms",
                flush=True,
            )


if __name__ == "__main__":
    main()
