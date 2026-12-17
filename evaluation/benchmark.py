"""Measure activity recognition on cached HMDB51 landmarks, held out by source video.

    uv run python evaluation/benchmark.py CACHE --part dev --methods baseline,handed=augment
    uv run python evaluation/benchmark.py CACHE --part test --methods ...   # once, at the end

--part dev cross-validates on the development sources (5 folds of whole source videos): use it to
choose. --part test trains on all development sources and tests on the frozen test sources in
split.json: use it once, for configurations chosen beforehand.

Training goes the product's way (see configured.py): usable clips only, cutoffs chosen on the
training data's own held-out sources. Every clip's outcome is saved, so report.py can put
confidence intervals on the results by resampling source videos.
"""

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import conditions
import configured
import hmdb
import numpy as np
import stgcn_embed
from configured import Config
from hmdb import ACTIVITIES, Clip

from cvpipeline.classifier import Example
from cvpipeline.features import Track, windows

NONE = "none"  # background, or unsure: anything that isn't naming an activity
SPLIT = Path(__file__).with_name("split.json")


@dataclass
class Method:
    """How clips become features, and the options for training and deciding."""

    name: str
    config: Config
    features: Callable[[Clip, str], np.ndarray]
    latest: Callable[[Track], np.ndarray | None]  # the last window, for live video


def configured_method(name: str) -> Method:
    config = Config.parse(name)

    @cache
    def features(clip: Clip, condition: str) -> np.ndarray:
        return configured.windows(conditions.apply(condition, clip.landmarks()), config)

    return Method(config.name, config, features, lambda track: configured.latest(track, config))


def stgcn_method(with_motion: bool) -> Method:
    """ST-GCN++ embeddings from stgcn_embed.py, with the product's training and decisions."""

    @cache
    def features(clip: Clip, condition: str) -> np.ndarray:
        if condition != "full":
            raise ValueError("ST-GCN++ embeddings were computed for clips as recorded only")
        track = conditions.apply(condition, clip.landmarks())
        mask = _kept_windows(track)
        if mask is None:
            return np.empty((0, 0))
        embeddings, ok = stgcn_embed.load_embeddings(
            clip.folder / "stgcn.npz", stgcn_embed.windows_of(track.times)
        )
        if len(mask) != len(ok):
            raise ValueError(f"Windows don't line up for {clip.name}")
        if (mask & ~ok).any():  # its embedding is zeros: never use it as if it were real
            raise ValueError(f"{clip.name} has windows the product keeps but ST-GCN++ didn't embed")
        embeddings = embeddings[mask].astype(np.float64)
        if not len(embeddings):
            return np.empty((0, 0))
        return np.concatenate([windows(track), embeddings], axis=1) if with_motion else embeddings

    def unavailable(track: Track) -> None:
        raise NotImplementedError("ST-GCN++ was compared on clips only")

    name = "stgcn_and_motion" if with_motion else "stgcn"
    return Method(name, Config(), features, unavailable)


def _kept_windows(track: Track) -> np.ndarray | None:
    """Which windows laid out every STEP from the start features.windows() keeps, or None if the
    body was never visible enough for any."""
    import cvpipeline.features as F

    signals = F._signals(track)
    if signals is None:
        return None
    size = round(F.WINDOW * F.RATE)
    starts = configured._starts(len(signals))
    return np.array([F._describe(signals[s : s + size]) is not None for s in starts], bool)


def method(name: str) -> Method:
    if name in ("stgcn", "stgcn_and_motion"):
        return stgcn_method(name == "stgcn_and_motion")
    return configured_method(name)


@dataclass
class Outcome:
    clip: str
    source: str
    label: str
    role: str
    usable: bool
    view: str
    body: str
    hand: str  # the busier hand over the whole clip: left, right or both
    said: str  # what the product would report for the clip: an activity, or NONE
    closed: str  # the most voted label with no cutoff and no novelty check
    windows: int
    activity_score: float  # mean over windows of the highest activity probability
    familiar: float  # share of windows that looked like something recorded


@cache
def natural_hand(clip: Clip) -> str:
    """Which hand did most of the moving, from the landmarks as recorded."""
    features = windows(Track.from_clip(clip.landmarks()))
    if not len(features):
        return "unknown"
    where = {name: i for i, name in enumerate(Config().feature_names)}

    def busy(side: str) -> float:
        return float(
            sum(
                features[:, where[f"{side}_wrist_{axis}:deviation"]].sum()
                + features[:, where[f"{side}_wrist_{axis}:speed"]].sum() / 4
                for axis in ("x", "y")
            )
        )

    left, right = busy("left"), busy("right")
    if left > 1.5 * right:
        return "left"
    if right > 1.5 * left:
        return "right"
    return "both"


def predict(model, method: Method, clip: Clip, condition: str) -> Outcome:
    x = method.features(clip, condition)
    common = dict(
        clip=clip.name,
        source=clip.source,
        label=clip.label,
        role=clip.role,
        usable=clip.usable,
        view=clip.view,
        body=clip.body,
        hand=natural_hand(clip),
    )
    if not len(x):
        return Outcome(**common, said=NONE, closed=NONE, windows=0, activity_score=0, familiar=0)
    raw = model.classifier.predict(x)
    said = configured.clip_decision(raw, model.cutoffs, model.config, model.background)
    closed = Counter(max(p.scores, key=p.scores.get) for p in raw).most_common(1)[0][0]
    activity_score = float(np.mean([max(p.scores.get(a, 0.0) for a in ACTIVITIES) for p in raw]))
    return Outcome(
        **common,
        said=said if said in ACTIVITIES else NONE,
        closed=closed,
        windows=len(x),
        activity_score=activity_score,
        familiar=float(np.mean([p.familiar for p in raw])),
    )


def examples_of(clips: list[Clip], method: Method) -> list[Example]:
    return [
        Example(c.label, c.source, method.features(c, "full"), c.role == "background")
        for c in clips
    ]


def relevant(clip: Clip, activities: list[str]) -> bool:
    """Activities the model wasn't trained on are left out, rather than counted as unknown."""
    return clip.role != "activity" or clip.label in activities


def part_of(clips: list[Clip], part: str) -> list[Clip]:
    test = set(json.loads(SPLIT.read_text())["test"])
    return [c for c in clips if (c.source in test) == (part == "test")]


def splits(clips: list[Clip], part: str) -> Iterator[tuple[list[Clip], list[Clip]]]:
    """(training clips, test clips) pairs: folds of DEV, or all of DEV against TEST."""
    if part == "test":
        yield part_of(clips, "dev"), part_of(clips, "test")
        return
    dev = part_of(clips, "dev")
    for held_out in hmdb.source_folds(dev):
        yield [c for c in dev if c.source not in held_out], [c for c in dev if c.source in held_out]


def models(
    clips: list[Clip],
    method: Method,
    activities: list[str],
    part: str,
    train_limit: int | None = None,
    seed: int = 0,
) -> Iterator[tuple[list[Clip], object, dict]]:
    """For each split: the clips to test, a model trained without them, and training details."""
    rng = np.random.default_rng(seed)
    for train, test in splits(clips, part):
        train = [c for c in train if c.usable and (c.label in activities or c.role == "background")]
        if train_limit:
            train = limit_per_activity(train, train_limit, rng)
        started = time.perf_counter()
        model, info = configured.train(examples_of(train, method), method.config)
        info = {
            **info,
            "seconds": time.perf_counter() - started,
            "clips": len(train),
            "windows": int(sum(len(method.features(c, "full")) for c in train)),
        }
        yield [c for c in test if relevant(c, activities)], model, info


def limit_per_activity(clips: list[Clip], limit: int, rng: np.random.Generator) -> list[Clip]:
    """Keep `limit` clips of each activity, from as many source videos as possible."""
    kept = [c for c in clips if c.role == "background"]
    for label in sorted({c.label for c in clips if c.role == "activity"}):
        own = [c for c in clips if c.label == label]
        rng.shuffle(own)
        own.sort(key=lambda c: sum(o.source == c.source for o in own))
        kept += own[:limit]
    return kept


def run(
    clips: list[Clip],
    method: Method,
    activities: list[str],
    test_conditions: list[str],
    part: str,
    train_limit: int | None = None,
) -> dict:
    outcomes: dict[str, list[Outcome]] = {c: [] for c in test_conditions}
    trained = []
    for test, model, info in models(clips, method, activities, part, train_limit):
        trained.append(info)
        for clip in test:
            for condition in test_conditions:
                outcomes[condition].append(predict(model, method, clip, condition))
    return {
        "method": method.name,
        "part": part,
        "activities": activities,
        "train_limit": train_limit,
        "trained": trained,
        "conditions": {
            condition: {
                "summary": {
                    "all": summarise(found, activities),
                    "usable": summarise([o for o in found if o.usable], activities),
                },
                "outcomes": [asdict(o) for o in found],
            }
            for condition, found in outcomes.items()
        },
    }


def truth(outcome: dict) -> str:
    return outcome["label"] if outcome["role"] == "activity" else NONE


def summarise(outcomes: list, activities: list[str]) -> dict:
    """Per-class and overall results for some clip outcomes (Outcome or its dict)."""
    found = [asdict(o) if isinstance(o, Outcome) else o for o in outcomes]
    per_class = {}
    for name in activities:
        tp = sum(o["said"] == name and truth(o) == name for o in found)
        fp = sum(o["said"] == name and truth(o) != name for o in found)
        fn = sum(o["said"] != name and truth(o) == name for o in found)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "clips": tp + fn}

    rows = [*activities, "background", "unknown"]
    confusion = {a: dict.fromkeys([*activities, NONE], 0) for a in rows}
    for o in found:
        confusion[o["label"] if o["role"] == "activity" else o["role"]][o["said"]] += 1

    stages = Counter()
    for o in found:
        if o["role"] != "activity":
            continue
        if not o["windows"]:
            stages["no_windows"] += 1
        elif o["said"] == o["label"]:
            stages["correct"] += 1
        elif o["said"] != NONE:
            stages["wrong_activity"] += 1
        elif o["closed"] == o["label"]:
            stages["rejected_but_right"] += 1
        else:
            stages["rejected_and_wrong"] += 1

    def alarms(role: str) -> list[int]:
        own = [o for o in found if o["role"] == role]
        return [sum(o["said"] != NONE for o in own), len(own)]

    known = [o for o in found if o["role"] == "activity" and o["windows"]]
    unknown = [o for o in found if o["role"] == "unknown" and o["windows"]]
    background = [o for o in found if o["role"] == "background" and o["windows"]]
    activity_clips = [o for o in found if o["role"] == "activity"]
    return {
        "clips": len(found),
        "macro_f1": float(np.mean([c["f1"] for c in per_class.values()])),
        "recall": stages["correct"] / len(activity_clips) if activity_clips else 0.0,
        "per_class": per_class,
        "confusion": confusion,
        "activity_stages": dict(stages),
        "closed_set_accuracy": (
            sum(o["closed"] == o["label"] for o in known) / len(known) if known else 0.0
        ),
        "background_false_alarms": alarms("background"),
        "unknown_false_alarms": alarms("unknown"),
        "auroc_activity_vs_background": _auroc(
            [o["activity_score"] for o in known], [o["activity_score"] for o in background]
        ),
        "auroc_activity_vs_unknown": _auroc(
            [o["activity_score"] * o["familiar"] for o in known],
            [o["activity_score"] * o["familiar"] for o in unknown],
        ),
    }


def _auroc(positives: list[float], negatives: list[float]) -> float | None:
    if not positives or not negatives:
        return None
    p, n = np.array(positives)[:, None], np.array(negatives)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def landmark_coverage(clips: list[Clip]) -> dict:
    """How often landmarks were good enough, by camera view and how much of the body shows."""
    table: dict[str, dict] = {}
    for key in ("view", "body", "camera", "quality_tag", "label"):
        groups: dict[str, list[Clip]] = {}
        for clip in clips:
            groups.setdefault(getattr(clip, key), []).append(clip)
        table[key] = {
            value: {
                "clips": len(found),
                "usable": sum(c.usable for c in found) / len(found),
                "pose_coverage": float(np.mean([c.pose_coverage for c in found])),
                "hand_coverage": float(np.mean([c.hand_coverage for c in found])),
            }
            for value, found in sorted(groups.items())
        }
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--part", choices=["dev", "test"], required=True)
    parser.add_argument("--methods", default="baseline", help="comma-separated")
    parser.add_argument("--activities", default=",".join(ACTIVITIES))
    parser.add_argument("--conditions", default="full")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()

    clips = hmdb.load(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "coverage.json").write_text(json.dumps(landmark_coverage(clips), indent=1))
    activities = args.activities.split(",")
    for name in args.methods.split(","):
        chosen = method(name)
        result = run(
            clips, chosen, activities, args.conditions.split(","), args.part, args.train_limit
        )
        suffix = "" if activities == ACTIVITIES else "-" + "-".join(activities)
        limit = f"-limit{args.train_limit}" if args.train_limit else ""
        path = args.out / f"{args.part}-{chosen.name}{suffix}{limit}.json"
        path.write_text(json.dumps(result))
        for condition, found in result["conditions"].items():
            s = found["summary"]["usable"]
            print(
                f"{chosen.name} {condition}: macro F1 {s['macro_f1']:.3f}"
                f"  recall {s['recall']:.3f}  closed-set {s['closed_set_accuracy']:.3f}"
                f"  background alarms {s['background_false_alarms']}"
                f"  unknown alarms {s['unknown_false_alarms']}"
                f"  cutoffs {[t['cutoffs'] for t in result['trained']]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
