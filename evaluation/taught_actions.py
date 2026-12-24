"""How well an activity nobody wrote a rule for is recognised, once it is taught from a few clips.

  uv run python evaluation/taught_actions.py CACHE --out REPORT.json

CACHE is what `action_learning.py watch` made of HMDB51's development films. Each of its classes in
turn is the activity a home teaches: from a few of its clips, exactly as the Train page does
(`cvpipeline.custom.teach`), beside a library made as the shipped one is, but only of the same four
fifths of the films. It is then looked for in the clips of the remaining films, which neither the
model nor its library ever saw, in two ways:

- in most moments of a clip, which is how a model is tested when it is taught, and
- as monitoring tells it: ENOUGH of its last VOTES looks, one every VOTE_EVERY seconds. A clip too
  short for that many looks can't be recognised so, and isn't counted.

Monitoring goes on for hours, so what counts there is how often it begins to tell the activity
while watching something else (`false_a_minute`), and how much of that time it would say so
(`false_time`), rather than in how many clips.

The library holds clips of the very class that is taught, from other films, as the shipped one may
of what a home teaches. `kept_apart` is how often teaching found them and left them out.

No film clip is of a home, and there is nobody's own everyday movement to test against. What this
says is how teaching compares from one version of the program to the next.
"""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import action_learning
import hmdb
import numpy as np

from cvpipeline import custom
from cvpipeline.classifier import UNSURE, Example, clip_label
from cvpipeline.interactions import ENOUGH, VOTE_EVERY, VOTES
from cvpipeline.video_actions import EVERY

TAUGHT = (8, 16)  # clips of the activity
SPLITS = 2  # ways of dividing the films, of each of which two parts are looked in


def live(model: custom.Activities, clip: dict) -> tuple[str | None, bool]:
    """What monitoring would have told of whoever a clip shows, and whether the clip is long
    enough for it to tell anything."""
    votes: deque = deque(maxlen=VOTES)
    told, nothing = None, model.background | {UNSURE}
    for at, seen in zip(clip["answered"], clip["pictures"], strict=True):
        if votes and at < votes[-1][0] + VOTE_EVERY:
            continue
        [found] = model.predict(seen[None])
        votes.append((at, found.label))
        lately = [name for when, name in votes if when >= at - (VOTES + 1) * VOTE_EVERY]
        counted = Counter(name for name in lately if name not in nothing)
        if told is None and counted and counted.most_common(1)[0][1] >= ENOUGH:
            told = counted.most_common(1)[0][0]
    span = np.ptp(clip["answered"]) if len(clip["answered"]) else 0.0
    return told, span >= (ENOUGH - 1) * VOTE_EVERY


def measure(cache: Path, out: Path) -> None:
    clips = action_learning.read(cache)
    classes = sorted({clip["label"] for clip in clips})
    sources = [action_learning.hmdb_clip(clip) for clip in clips]
    runs: dict[tuple[str, int], list[dict]] = {}
    for seed in range(SPLITS):
        rng = np.random.default_rng(seed)
        folds = hmdb.source_folds(sources, seed=seed)
        for films in folds[:2]:
            held = [clip for clip in clips if clip["source"] in films]
            known = [clip for clip in clips if clip["source"] not in films]
            for new in classes:
                mine = [c for c in known if c["label"] == new and len(c["pictures"])]
                order = rng.permutation(len(mine))
                for count in TAUGHT:
                    taught = [mine[i] for i in order[:count]]
                    rest = [clip for clip in known if all(clip is not one for one in taught)]
                    runs.setdefault((new, count), []).append(
                        one(new, taught, action_learning.others(rest), held)
                    )
            print(f"split {seed}: looked in {len(held)} clips of {len(films)} films", flush=True)
    table = {
        f"{new}|{count}": {name: _mean(found, name) for name in found[0]}
        for (new, count), found in sorted(runs.items())
    }
    out.write_text(json.dumps(table, indent=1) + "\n")
    shown = ("found", "false", "found_live", "false_live", "false_a_minute", "false_time")
    shown += ("kept_apart", "passed")
    for count in TAUGHT:
        rows = [found for key, found in table.items() if key.endswith(f"|{count}")]
        print(f"\ntaught from {count} clips, over {len(rows)} classes")
        for name in shown:
            print(f"  {name:14} {np.mean([row[name] for row in rows]):.3f}")
    print(
        f"\n{'class':11}"
        + "".join(f"{name + '@' + str(c):>18}" for c in TAUGHT for name in shown[:5])
    )
    for new in classes:
        cells = [table[f"{new}|{count}"][name] for count in TAUGHT for name in shown[:5]]
        print(f"{new:11}" + "".join(f"{value:18.2f}" for value in cells))


def one(new: str, taught: list[dict], others: dict, held: list[dict]) -> dict:
    """Teach it, and look for it."""
    examples = [Example(new, clip["source"], clip["pictures"], False) for clip in taught]
    model, report, gates = custom.teach(examples, others)
    layer = model.activities
    moments = [layer.predict(clip["pictures"]) if len(clip["pictures"]) else [] for clip in held]
    said = [clip_label(found) if found else None for found in moments]
    told = [live(layer, clip) for clip in held]
    truth = np.array([clip["label"] == new for clip in held])
    # Of everything else it watched: for how long, and how much of that it took for the new one
    other = [(clip, found) for clip, found in zip(held, moments, strict=True) if found]
    other = [(clip, found) for clip, found in other if clip["label"] != new]
    minutes = sum(float(np.ptp(clip["answered"])) + EVERY for clip, _ in other) / 60
    taken = sum(one.label == new for _, found in other for one in found)
    long = np.array([enough for _, enough in told])
    found, alive = np.array([name == new for name in said]), np.array([t == new for t, _ in told])
    failed = [check["name"] for check in gates["checks"] if not check["passed"]]
    return {
        "found": found[truth].mean(),
        "false": found[~truth].mean(),
        "found_live": alive[truth & long].mean() if (truth & long).any() else np.nan,
        "false_live": alive[~truth & long].mean(),
        "false_a_minute": alive[~truth].sum() / minutes,
        "false_time": taken / sum(len(found) for _, found in other),
        "long_enough": long.mean(),
        "cutoff": layer.cutoff,
        "kept_apart": any(new.replace("_", " ") in warning for warning in report["warnings"]),
        # Nothing here is anybody's everyday movement, so that check can't pass
        "passed": failed in ([], ["everyday_movement"]),
        "own_test_found": report["selected_metrics"]["recognised"][new] / len(taught),
    }


def _mean(found: list[dict], name: str) -> float:
    return round(float(np.nanmean([float(run[name]) for run in found])), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    measure(options.cache, options.out)


if __name__ == "__main__":
    main()
