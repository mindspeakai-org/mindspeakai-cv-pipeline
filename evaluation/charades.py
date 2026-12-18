"""Recognition in genuine continuous footage: untrimmed Charades videos of people at home.

Charades (Sigurdsson et al., 2016) is licensed for non-commercial research and evaluation; it must
not be redistributed, so only aggregate numbers leave this machine. Its videos are about 30
seconds of someone doing a few everyday things in their own home, labelled with when each action
starts and ends. Three of its actions are close to ours:

    c106 Drinking from a cup/glass/bottle   -> drink
    c065 Eating a sandwich, c156 eating     -> eat
    c144 Fixing their hair                  -> brush_hair (fixing is broader than brushing)

Everything else in a video counts as other movement, where any announcement is a false alarm.
Models are trained on all HMDB51 development sources, exactly as for the final test; Charades is
never trained on and nothing is chosen with it.

    uv run python evaluation/charades.py HMDB_CACHE CHARADES_CACHE CHARADES_CSV --methods baseline
"""

import argparse
import csv
import json
from pathlib import Path

import benchmark
import hmdb
import numpy as np
from hmdb import ACTIVITIES
from streams import Segment, play, recognising_with, score

from cvpipeline.features import Track
from cvpipeline.landmarks import ClipLandmarks

ACTIONS = {"c106": "drink", "c065": "eat", "c156": "eat", "c144": "brush_hair"}


def load(cache: Path, annotations: Path) -> list[dict]:
    """The videos whose landmarks were extracted, with their labelled activities."""
    rows = {r["id"]: r for r in csv.DictReader(annotations.open())}
    videos = []
    for found in sorted(cache.glob("*/*/quality.json")):
        name = found.parent.name
        if name not in rows or "error" in json.loads(found.read_text()):
            continue
        activities = []
        for action in filter(None, rows[name]["actions"].split(";")):
            code, start, end = action.split()
            if code in ACTIONS:
                activities.append((ACTIONS[code], float(start), float(end)))
        videos.append(
            {
                "name": name,
                "subject": rows[name]["subject"],
                "folder": found.parent,
                "activities": activities,
            }
        )
    return videos


def segments_of(video: dict, end: float, stream: int) -> list[Segment]:
    """The labelled activities, and the time between them as other movement."""
    found = [
        Segment(label, video["subject"], stream, max(a, 0.0), min(b, end))
        for label, a, b in video["activities"]
        if max(a, 0.0) < min(b, end)
    ]
    busy = sorted((s.start, s.end) for s in found)
    cursor = 0.0
    for a, b in busy + [(end, end)]:
        if a > cursor:
            found.append(Segment("other", video["subject"], stream, cursor, a))
        cursor = max(cursor, b)
    return found


def run(hmdb_clips, videos: list[dict], name: str, rules: dict | None = None) -> dict:
    method = benchmark.method(name)
    _, model, info = next(benchmark.models(hmdb_clips, method, ACTIVITIES, "test"))
    segments, episodes, costs = [], [], []
    with recognising_with(method, rules):
        for stream, video in enumerate(videos):
            landmarks = ClipLandmarks.load(video["folder"] / "landmarks.npz")
            track = Track.from_clip(landmarks)
            found, spent = play(model, track, stream, landmarks.duration)
            episodes += found
            costs += spent
            segments += segments_of(video, landmarks.duration, stream)
    return {
        "kind": "charades",
        "method": method.name,
        "part": "test",
        "condition": "full",
        "activities": ACTIVITIES,
        "rules": rules,
        "trained": info,
        "videos": len(videos),
        "people": len({v["subject"] for v in videos}),
        "decision_ms": {
            "median": float(np.median(costs) * 1000),
            "p95": float(np.percentile(costs, 95) * 1000),
        },
        **score(segments, episodes, ACTIVITIES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("hmdb", type=Path)
    parser.add_argument("charades", type=Path)
    parser.add_argument("annotations", type=Path, help="Charades_v1_test.csv")
    parser.add_argument("--methods", default="baseline")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()

    clips = hmdb.load(args.hmdb)
    videos = load(args.charades, args.annotations)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.methods.split(","):
        result = run(clips, videos, name)
        path = args.out / f"charades-{result['method']}.json"
        path.write_text(json.dumps(result))
        s = result["summary"]
        print(
            f"{result['method']}: {result['videos']} videos, {result['people']} people,"
            f" {s['hours']:.2f} h. Found {s['found']}/{s['activity_segments']}"
            f" {s['per_class']}. False alarms/h {s['false_alarms_per_hour']:.1f}"
            f" wrong {s['wrong_activity']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
