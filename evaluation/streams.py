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


def play(model, track: Track, stream: int) -> tuple[list[Episode], list[float]]:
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
        current.end = float(track.times[-1])
    return episodes, costs


def joined(clips: list[Clip], condition: str) -> tuple[Track, list[tuple[Clip, float, float]]]:
    """Clips end to end as one track, and where each sits."""
    parts, placed, offset = [], [], 0.0
    for clip in clips:
        track = conditions.apply(condition, clip.landmarks())
        if len(track.times) < 2:
            continue
        times = track.times - track.times[0] + offset
        # Each clip keeps its own picture shape: scale x so the stream can use one aspect.
        pose, hands = track.pose.copy(), track.hands.copy()
        pose[:, :, 0] *= track.aspect
        hands[:, :, :, 0] *= track.aspect
        parts.append((times, pose, hands))
        placed.append((clip, times[0], times[-1]))
        offset = times[-1] + 1 / 30
    times = np.concatenate([p[0] for p in parts])
    pose = np.concatenate([p[1] for p in parts])
    hands = np.concatenate([p[2] for p in parts])
    return Track(times, pose, hands, 1.0), placed


def score(segments: list[Segment], episodes: list[Episode], activities: list[str]) -> dict:
    """One record per segment, so that results can be resampled by source."""

    def overlaps(e: Episode, s: Segment) -> bool:
        return e.stream == s.stream and e.start <= s.end + LAG and e.end >= s.start

    wanted = [s for s in segments if s.label in activities]
    right = [e for e in episodes if any(overlaps(e, s) and s.label == e.label for s in wanted)]
    wrong = [e for e in episodes if e not in right and any(overlaps(e, s) for s in wanted)]
    alarms = [e for e in episodes if e not in right and e not in wrong]
    records = []
    for s in segments:
        own = [e for e in episodes if overlaps(e, s) and e.label == s.label]
        starting = [e for e in episodes if e.stream == s.stream and s.start <= e.start < s.end]
        record = {
            "label": s.label,
            "source": s.source,
            "seconds": s.end - s.start,
            "false_alarms": sum(e in alarms for e in starting),
            "wrong_activity": sum(e in wrong for e in starting),
        }
        if s.label in activities:
            first = min((e.start for e in own), default=None)
            covered = sum(max(0.0, min(e.end, s.end) - max(e.start, s.start)) for e in own)
            record |= {
                "found": bool(own),
                "latency": None if first is None else max(first - s.start, 0.0),
                "pieces": len(own),  # 1 is steady; more means the announcement flickered
                "coverage": covered / max(s.end - (first or s.start), 1e-6) if own else 0.0,
            }
        records.append(record)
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
    announced = len(found) + false_alarms + wrong
    return {
        "hours": hours,
        "activity_segments": len(wanted),
        "found": len(found),
        "missed": len(wanted) - len(found),
        "event_recall": len(found) / len(wanted) if wanted else 0.0,
        "per_class": per_class,
        "false_alarms": false_alarms,
        "false_alarms_per_hour": false_alarms / other_hours if other_hours else 0.0,
        "wrong_activity": wrong,
        "share_of_announcements_right": len(found) / announced if announced else None,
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
                found, spent = play(model, track, stream)
                episodes += found
                costs += spent
                segments += [
                    Segment(c.label if c.label in activities else "other", c.source, stream, a, b)
                    for c, a, b in placed
                ]
                stream += 1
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
