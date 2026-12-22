"""Where posture accuracy is lost, stage by stage, from a frame dump of human.py (dev only).

  uv run python evaluation/human.py FOOTAGE --only posture --frames dev-frames.jsonl.gz ...
  uv run python evaluation/attribution.py dev-frames.jsonl.gz --out attribution.json

Every labelled frame of the posture footage shows one person (PHASE_9A.md). Each is put in the
first stage that lost them, in the order the pipeline runs:

1. detector: no person box at all, even a weak one
2. confidence: only weak boxes (under the detector's threshold), which never start a track
3. verification: a strong box, held as an unverified candidate
4. tracking: a strong box, but nobody followed or held there
5. pose: shown, posture unknown, no body points read lately
6. unknown: shown, body points read, posture unknown (by the rule's reason)
7. smoothing: shown with the wrong posture, though the latest reading was right
8. classification: shown with the wrong posture, the latest reading wrong too
9. right

"Shown" is a person the room shows with the labelled posture, else the largest one, as human.py
scores. Stages 5 to 8 rest on the posture of that
person; the footage has no boxes, so a shown box that is not the labelled person (a coat) can
end up in them too. Readings come from the dump's `reading` (human.py --frames, Phase 9A.1 on).
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

STAGES = (
    "1 detector",
    "2 confidence",
    "3 verification",
    "4 tracking",
    "5 pose",
    "6 unknown",
    "7 smoothing",
    "8 classification",
    "9 right",
)
CLASSES = ("sitting", "standing", "walking", "lying")


def stage(row: dict) -> tuple[str, str | None, str | None]:
    """The frame's stage, the posture shown (or None), and the latest reading's reason."""
    shown = [t for t in row["tracks"] if t["observed"]]
    if not shown:
        if not row["people"]:
            return ("2 confidence" if row["weak"] else "1 detector"), None, None
        return ("3 verification" if row["candidates"] else "4 tracking"), None, None
    right = [t for t in shown if t["posture"]["state"] == expected(row["label"])]
    track = right[0] if right else max(shown, key=_area)  # as human.py scores
    state = track["posture"]["state"]
    reading = track.get("reading") or [None, None, None]
    if state == "unknown":
        return ("6 unknown" if track["pose"] else "5 pose"), state, reading[1]
    if state == expected(row["label"]):
        return "9 right", state, reading[1]
    return (
        ("7 smoothing" if reading[0] == expected(row["label"]) else "8 classification"),
        state,
        (reading[1]),
    )


def _area(track: dict) -> float:
    x1, y1, x2, y2 = track["bbox"]
    return (x2 - x1) * (y2 - y1)


def expected(label: str) -> str:
    return "lying" if label == "floor" else label


def attribute(rows: list[dict]) -> dict:
    seconds = defaultdict(Counter)  # group -> stage -> seconds
    reasons = defaultdict(Counter)  # stage -> reason -> seconds
    confusion = Counter()  # (real, shown) -> seconds
    for row in rows:
        if row["label"] is None:
            continue
        where, shown, reason = stage(row)
        real = expected(row["label"])
        for group in ("all", real, f"scenario/{row['scenario']}"):
            seconds[group][where] += row["lasts"]
        if where in ("6 unknown", "7 smoothing", "8 classification"):
            reasons[where][reason or "none"] += row["lasts"]
        confusion[(real, shown or "nobody")] += row["lasts"]
    found = {
        "stages": {g: _shares(c) for g, c in sorted(seconds.items())},
        "reasons": {s: _shares(c) for s, c in sorted(reasons.items())},
        "funnel": _funnel(seconds["all"]),
        "classes": _classes(confusion),
    }
    return found


def _shares(counts: Counter) -> dict:
    total = sum(counts.values())
    return {
        "seconds": round(total, 1),
        **{k: round(v / total, 4) for k, v in sorted(counts.items(), key=lambda x: x[0])},
    }


def _funnel(counts: Counter) -> dict:
    """Recall after each stage: the share of labelled time still held by it."""
    total = sum(counts.values())
    lost, found = 0.0, {}
    names = {
        "1 detector": "any person box (from the weakest)",
        "2 confidence": "a box over the threshold",
        "3 verification": "followed or held (after the tracker)",
        "4 tracking": "shown (after verification)",
        "5 pose": "shown with body points lately",
        "6 unknown": "a posture given",
        "8 classification": "the right posture",
    }
    for name in STAGES[:-1]:
        lost += counts[name]
        if name in names:
            found[names[name]] = round(1 - lost / total, 4)
    shown = total - sum(counts[s] for s in STAGES[:4])
    given = shown - counts["5 pose"] - counts["6 unknown"]
    found["right, of the time shown"] = round(counts["9 right"] / shown, 4) if shown else None
    found["right, of the time a posture was given"] = (
        round(counts["9 right"] / given, 4) if given else None
    )
    return found


def _classes(confusion: Counter) -> dict:
    found = {}
    for name in CLASSES:
        tp = confusion[(name, name)]
        real = sum(v for (r, _), v in confusion.items() if r == name)
        said = sum(v for (_, s), v in confusion.items() if s == name)
        precision = tp / said if said else 0.0
        recall = tp / real if real else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        found[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "seconds": round(real, 1),
        }
    found["macro_f1"] = round(sum(found[n]["f1"] for n in CLASSES) / len(CLASSES), 4)
    return found


def read(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, "rt") as lines:
        for line in lines:
            row = json.loads(line)
            row["scenario"] = _scenario(row["clip"])
            rows.append(row)
    return rows


def _scenario(clip: str) -> str:
    return clip.split("/")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("frames", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = attribute(read(args.frames))
    args.out.write_text(json.dumps(found, indent=2) + "\n")
    for name, value in found["funnel"].items():
        print(f"{name:45s} {value}")
    print(json.dumps(found["stages"]["all"], indent=1))


if __name__ == "__main__":
    main()
