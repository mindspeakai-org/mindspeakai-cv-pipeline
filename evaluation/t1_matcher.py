"""The reference project's few-shot action matcher, on the same clips, folds and embeddings.

    uv run python evaluation/t1_matcher.py CACHE --part dev

That project (Home Tower) recognises an action by its distance to taught demonstrations of it: the
mean cosine distance to the 3 nearest, accepted under a threshold (0.138 for these embeddings) and
only if the next action is at least 1.15 times as far. It teaches the target actions only, so
everything else, background included, must be rejected. Here each clip is read once, as the mean
of its windows' embeddings, as that project reads a whole movement once. Its energy gate (reject
movement much slower than every demonstration) has no counterpart in these features and is left
out.

Results are written in benchmark.py's format so report.py can compare them:
    t1_matcher            the threshold as shipped
    t1_matcher_calibrated the threshold chosen that project's way on each fold's training sources
                          (left out by source): most activities right with at most 5% of other
                          movement accepted

With --features motion the same matcher reads the product's own movement features instead
(standardised on each fold's training clips), as motion_matcher_calibrated. It separates what the
embedding contributes from what reading a whole clip against its nearest demonstrations does.

    uv run python evaluation/t1_matcher.py CACHE --part dev --features motion
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import benchmark
import hmdb
import numpy as np
from benchmark import NONE, Outcome
from hmdb import ACTIVITIES, Clip

THRESHOLD, NEAREST, MARGIN = 0.138, 3, 1.15  # home_tower.stgcn.NeuralEncoder, actions.MARGIN
MAX_ACCEPTED = 0.05
THRESHOLDS = np.round(np.arange(0.02, 0.6001, 0.005), 3)


METHODS = {"stgcn": "stgcn", "motion": "baseline"}  # benchmark.py's method for each


def embedding(clip: Clip, features: str) -> np.ndarray | None:
    """The clip read as a whole: the mean of its windows."""
    found = benchmark.method(METHODS[features]).features(clip, "full")
    return found.mean(axis=0) if len(found) else None


def scaled(raw: dict[str, np.ndarray], train: list[Clip], standardise: bool) -> dict:
    """Unit vectors for cosine distance, standardised on the training clips if asked."""
    if standardise:
        known = np.array([raw[c.name] for c in train if c.name in raw])
        mean, spread = known.mean(axis=0), known.std(axis=0) + 1e-9
        raw = {name: (v - mean) / spread for name, v in raw.items()}
    return {name: v / max(float(np.linalg.norm(v)), 1e-12) for name, v in raw.items()}


def distances(query: np.ndarray, library: dict[str, np.ndarray]) -> dict[str, float]:
    """Per action, the mean cosine distance to its NEAREST closest demonstrations."""
    return {
        action: float(np.sort(1 - demos @ query)[:NEAREST].mean())
        for action, demos in library.items()
    }


def read(found: dict[str, float], threshold: float) -> str:
    ranked = sorted(found.items(), key=lambda item: item[1])
    action, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else np.inf
    return action if best <= threshold and second >= MARGIN * best else NONE


def calibrate(train: list[Clip], vectors: dict[str, np.ndarray]) -> float:
    """Leave each training source out in turn: the threshold that gets the most activity clips
    right while accepting at most MAX_ACCEPTED of the other clips as an activity."""
    readings = []
    for clip in train:
        if clip.name not in vectors:
            continue
        library = library_of([c for c in train if c.source != clip.source], vectors)
        if len(library) == len(ACTIVITIES):
            readings.append((clip, distances(vectors[clip.name], library)))
    best, chosen = -1, THRESHOLDS[0]
    for threshold in THRESHOLDS:
        said = [(clip, read(found, threshold)) for clip, found in readings]
        others = [s for c, s in said if c.role != "activity"]
        accepted = sum(s != NONE for s in others) / max(len(others), 1)
        right = sum(s == c.label for c, s in said if c.role == "activity")
        if accepted <= MAX_ACCEPTED and right > best:
            best, chosen = right, float(threshold)
    return chosen


def library_of(clips: list[Clip], vectors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    library = {}
    for action in ACTIVITIES:
        demos = [vectors[c.name] for c in clips if c.label == action and c.name in vectors]
        if len(demos) >= NEAREST:
            library[action] = np.array(demos)
    return library


def run(clips: list[Clip], part: str, calibrated: bool, features: str = "stgcn") -> dict:
    selected = benchmark.part_of(clips, "dev") if part == "dev" else clips
    raw = {c.name: v for c in selected if (v := embedding(c, features)) is not None}
    outcomes, trained = [], []
    for train, test in benchmark.splits(clips, part):
        # As the product trains: usable clips, activities and background (never unknown).
        train = [c for c in train if c.usable and c.role in ("activity", "background")]
        vectors = scaled(raw, train, standardise=features == "motion")
        threshold = calibrate(train, vectors) if calibrated else THRESHOLD
        library = library_of(train, vectors)
        trained.append({"cutoffs": {"*": threshold}, "clips": len(train)})
        test = [c for c in test if benchmark.relevant(c, ACTIVITIES)]
        for clip in test:
            common = dict(
                clip=clip.name,
                source=clip.source,
                label=clip.label,
                role=clip.role,
                usable=clip.usable,
                view=clip.view,
                body=clip.body,
                hand=benchmark.natural_hand(clip),
            )
            if clip.name not in vectors:
                outcomes.append(
                    Outcome(
                        **common,
                        said=NONE,
                        closed=NONE,
                        windows=0,
                        activity_score=0.0,
                        familiar=0.0,
                    )
                )
                continue
            found = distances(vectors[clip.name], library)
            nearest = min(found, key=found.get)
            said = read(found, threshold)
            outcomes.append(
                Outcome(
                    **common,
                    said=said,
                    closed=nearest,
                    windows=len(benchmark.method(METHODS[features]).features(clip, "full")),
                    activity_score=1 - found[nearest],
                    familiar=float(found[nearest] <= threshold),
                )
            )
    name = ("t1_matcher" if features == "stgcn" else "motion_matcher") + (
        "_calibrated" if calibrated else ""
    )
    return {
        "method": name,
        "part": part,
        "activities": ACTIVITIES,
        "train_limit": None,
        "trained": trained,
        "conditions": {
            "full": {
                "summary": {
                    "all": benchmark.summarise(outcomes, ACTIVITIES),
                    "usable": benchmark.summarise([o for o in outcomes if o.usable], ACTIVITIES),
                },
                "outcomes": [asdict(o) for o in outcomes],
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--part", choices=["dev", "test"], required=True)
    parser.add_argument("--features", choices=list(METHODS), default="stgcn")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    clips = hmdb.load(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    # The shipped threshold belongs to the ST-GCN++ embeddings; other features are calibrated only.
    for calibrated in (False, True) if args.features == "stgcn" else (True,):
        result = run(clips, args.part, calibrated, args.features)
        (args.out / f"{args.part}-{result['method']}.json").write_text(json.dumps(result))
        s = result["conditions"]["full"]["summary"]["usable"]
        print(
            f"{result['method']}: macro F1 {s['macro_f1']:.3f}  recall {s['recall']:.3f}"
            f"  closed-set {s['closed_set_accuracy']:.3f}"
            f"  background alarms {s['background_false_alarms']}"
            f"  unknown alarms {s['unknown_false_alarms']}"
            f"  thresholds {[t['cutoffs']['*'] for t in result['trained']]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
