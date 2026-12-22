"""Rules against learned classifiers, on every pose read in development footage.

  uv run python evaluation/posture_learning.py dev-frames.jsonl.gz [more dumps] \\
      --out learning.json [--save src/cvpipeline/data/posture_model.json]

The dumps come from `human.py --frames` (development footage only, PHASE_9A_1.md), which writes
body points on frames where a pose was read. Each such pose of the labelled person (the largest
person with a pose, in a labelled frame) is one sample. Labels: sitting, standing and lying
(fallen counts as lying); walking is upright, so it is standing here, as for the rules, whose
walking comes from movement. `--walking` keeps it as a class, with the person's speed added.

Validation leaves one person out at a time (GMDCSA24's subject 1, subject 2, and each stage 2
clip, each a different person), so no recording's frames are split between training and
testing. Each classifier is scored out of fold, alone and as the hybrid the pipeline runs (the
rules where they answer, the classifier where they say unknown); the rules on the same samples.
Unknown counts as wrong, and is reported as a share. The unsure threshold is swept, and each
classifier's chosen as the best hybrid macro F1 among thresholds where the hybrid is right, when
it answers, within AS_RELIABLE of the rules alone: the model may answer only where it is about as
reliable as the rules, and says unknown otherwise. Since unknown counts as wrong in macro F1, the
best macro F1 alone would have the model guess nearly always.

`--save` trains the forest on all samples but NOT_SHIPPED, with the chosen threshold, and
writes it for `cvpipeline.posture_model`, which is distributed with the package.
`--save-folds DIR` writes one model per person, each trained
without that person (`DIR/<group>.json`, `/` written `__`), and `DIR/all.json`; `human.py
--posture-folds DIR` then scores each clip with the model that never saw its person, so the
whole pipeline is measured with the learned classifier, out of fold.
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from human import fold_name, group_of
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from cvpipeline.pose import Pose
from cvpipeline.posture_model import PostureModel, Tree, features
from cvpipeline.scene import Detection

UNSURE = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
AS_RELIABLE = 0.01  # how much less often than the rules the hybrid may be right when it answers


def samples(paths: list[Path], walking: bool) -> tuple:
    rows_x, rows_y, groups, rules, clips = [], [], [], [], []
    for path in paths:
        with gzip.open(path, "rt") as lines:
            for line in lines:
                row = json.loads(line)
                label = row["label"]
                posed = [t for t in row["tracks"] if t.get("points")]
                if label is None or not posed:
                    continue
                track = max(posed, key=lambda t: _area(t["bbox"]))
                furniture = [Detection(0, name, tuple(box), 1.0) for name, box in row["objects"]]
                values = features(
                    Pose(np.asarray(track["points"]), row["t"]), track["bbox"], furniture
                )
                if walking:
                    values = np.append(values, track.get("speed") or 0.0)
                rows_x.append(values)
                rows_y.append(_target(label, walking))
                groups.append(group_of(row["clip"]))
                rules.append(
                    _target(track["reading"][0], walking) if track.get("reading") else None
                )
                clips.append(row["clip"])
    return np.array(rows_x), np.array(rows_y), np.array(groups), rules, clips


def _target(label: str, walking: bool) -> str:
    if label == "floor":
        return "lying"
    if label == "walking" and not walking:
        return "standing"
    return label


def _area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def classifiers() -> dict:
    return {
        "logistic": lambda: LogisticRegression(max_iter=4000, C=0.5, class_weight="balanced"),
        "forest": lambda: RandomForestClassifier(
            100, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=4
        ),
        "boosting": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, class_weight="balanced", random_state=0
        ),
    }


def out_of_fold(make, x, y, groups) -> np.ndarray:
    """Each sample's class probabilities from a model that never saw its person."""
    classes = sorted(set(y))
    found = np.zeros((len(y), len(classes)))
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        model = make()
        if model.__class__ is LogisticRegression:
            mean, scale = _standard(x[train])
            model.fit((x[train] - mean) / scale, y[train])
            probabilities = model.predict_proba((x[test] - mean) / scale)
        else:
            model.fit(x[train], y[train])
            probabilities = model.predict_proba(x[test])
        for column, name in enumerate(model.classes_):
            found[test, classes.index(name)] = probabilities[:, column]
    return found


def _standard(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = x.std(axis=0)
    return x.mean(axis=0), np.where(scale > 1e-9, scale, 1.0)


def score(truth, said) -> dict:
    """Per class precision, recall and F1; unknown (None) counts as wrong."""
    classes = sorted(set(truth))
    found = {}
    for name in classes:
        tp = sum(t == s == name for t, s in zip(truth, said, strict=True))
        real = sum(t == name for t in truth)
        claimed = sum(s == name for s in said)
        precision, recall = tp / claimed if claimed else 0.0, tp / real if real else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        found[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "samples": real,
        }
    known = [(t, s) for t, s in zip(truth, said, strict=True) if s is not None]
    found["macro_f1"] = round(float(np.mean([found[n]["f1"] for n in classes])), 4)
    found["accuracy"] = round(sum(t == s for t, s in zip(truth, said, strict=True)) / len(truth), 4)
    found["unknown"] = round(1 - len(known) / len(truth), 4)
    found["accuracy_when_known"] = (
        round(sum(t == s for t, s in known) / len(known), 4) if known else None
    )
    return found


# Footage whose terms don't clearly allow training a model that is distributed: the two UP-Fall
# views (its licence isn't stated where it was downloaded). Used for development measurements,
# where nothing is distributed, but left out of the shipped model.
NOT_SHIPPED = ("stage2/upfall_cam1", "stage2/upfall_cam2")


def trained(x: np.ndarray, y: np.ndarray, unsure: float) -> PostureModel:
    """The forest, trained on these samples, as cvpipeline.posture_model uses it."""
    forest = classifiers()["forest"]().fit(x, y)
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        values = tree.value[:, 0, :]
        shares = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
        trees.append(
            Tree(tree.children_left, tree.children_right, tree.feature, tree.threshold, shares)
        )
    return PostureModel(tuple(forest.classes_), tuple(trees), unsure)


def _write(model: PostureModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict()) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("frames", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--walking", action="store_true", help="walking as a class, with speed")
    parser.add_argument("--save", type=Path, help="write the logistic regression here")
    parser.add_argument("--save-folds", type=Path, help="write a model per left-out person here")
    args = parser.parse_args()
    x, y, groups, rules, clips = samples(args.frames, args.walking)
    classes = sorted(set(y))
    found = {
        "samples": len(y),
        "classes": dict(Counter(y.tolist())),
        "groups": dict(Counter(groups.tolist())),
        "rules": score(y.tolist(), [r if r in classes else None for r in rules]),
        "learned": {},
    }
    ruled = [r if r in classes else None for r in rules]
    best = {}
    for name, make in classifiers().items():
        probabilities = out_of_fold(make, x, y, groups)
        alone, hybrid = {}, {}
        for unsure in UNSURE:
            said = [
                classes[i] if p[i] >= unsure else None
                for p, i in zip(probabilities, probabilities.argmax(axis=1), strict=True)
            ]
            alone[str(unsure)] = score(y.tolist(), said)
            mixed = [r if r is not None else s for r, s in zip(ruled, said, strict=True)]
            hybrid[str(unsure)] = score(y.tolist(), mixed)
        floor = found["rules"]["accuracy_when_known"] - AS_RELIABLE
        reliable = [u for u in hybrid if hybrid[u]["accuracy_when_known"] >= floor]
        if not reliable:  # never as reliable as the rules: its most cautious threshold, flagged
            reliable = [str(UNSURE[-1])]
            print(f"{name} is never right as often as the rules when it answers", flush=True)
        chosen = max(reliable, key=lambda u: hybrid[u]["macro_f1"])
        found["learned"][name] = {
            "chosen_unsure": float(chosen),
            "as_reliable_as_rules": hybrid[chosen]["accuracy_when_known"] >= floor,
            "alone": alone,
            "hybrid": hybrid,
        }
        best[name] = float(chosen)
        print(
            f"{name}: unsure {chosen}, hybrid {hybrid[chosen]['macro_f1']}, "
            f"alone {alone[chosen]['macro_f1']}",
            flush=True,
        )
    print("rules", found["rules"]["macro_f1"])
    if args.save:
        shippable = ~np.isin(groups, NOT_SHIPPED)
        _write(trained(x[shippable], y[shippable], best["forest"]), args.save)
        found["saved"] = {"path": str(args.save), "samples": int(shippable.sum())}
    if args.save_folds:
        for group in sorted(set(groups.tolist())):
            keep = groups != group
            _write(trained(x[keep], y[keep], best["forest"]), args.save_folds / fold_name(group))
        _write(trained(x, y, best["forest"]), args.save_folds / "all.json")
        found["folds"] = str(args.save_folds)
    args.out.write_text(json.dumps(found, indent=2) + "\n")


if __name__ == "__main__":
    main()
