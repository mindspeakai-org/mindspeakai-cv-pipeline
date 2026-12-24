"""Teach Phase 9D's two learned parts from labelled clips, and measure them on films new to them.

  uv run python evaluation/action_learning.py watch DATASET CACHE [--part 0 --of 6]
  uv run python evaluation/action_learning.py learn CACHE --out REPORT.json [--save] [--folds DIR]
  uv run python evaluation/action_learning.py library CACHE

DATASET is the folder with HMDB51's `videos/<class>/*.avi` and the `landmarks/` that
`extract_dataset.py` made from them. Only clips of the development films in `split.json` are opened.
The reserved ones never are.

`watch` runs the shipped code over each clip, as monitoring would: its body points through
`cvpipeline.movement`, and pictures of the person five times a second through
`cvpipeline.video_actions`. It keeps the numbers, never pictures.

`learn` teaches, from those numbers:

- the head on the video model's 600 answers (multinomial logistic regression), and
- the forest on movement alone (`cvpipeline.movement_model`).

Clips cut from one film share people and rooms, so films are split into five parts and each clip is
scored by models taught without its film, for SPLITS different splits. A clip counts as recognised
if any moment of it is, which is how monitoring would see it. `--save` teaches both on every clip
and writes them into the package. `--folds DIR` writes the pairs of the first split and which films
each hasn't seen, so that `actions_compare.py` can measure the whole program on clips its models
never saw.

`library` writes into the package what activities taught at home are told from
(`cvpipeline.custom.library`): a few moments of PER clips of each class, from as many films as
there are, as the video model's answers.

Classes nobody has labelled clips for (brushing teeth, a phone at the ear, picking up, putting
down, reaching, bending) can't be taught here, and are not claimed.
"""

import argparse
import json
import time
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import cv2
import hmdb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from cvpipeline import custom, movement_model, video_actions
from cvpipeline.classifier import Example
from cvpipeline.landmarks import ClipLandmarks
from cvpipeline.movement import rows
from cvpipeline.movement_model import MovementModel
from cvpipeline.posture_model import Tree
from cvpipeline.video_actions import LONGEST, OTHER, Head, VideoModel, squash

HERE = Path(__file__).parent
# What each class shows, as the program calls it. Pouring and smoking are never told: they are
# learned so as not to be taken for drinking. The other classes are taught under their own names,
# which does better than lumping them together, and then count as OTHER.
KINDS = {
    "drink": "drinking",
    "eat": "eating",
    "brush_hair": "combing_hair",
    "wave": "waving",
    "smoke": "smoking",
    "pour": "pouring",
}
# From body points alone, drinking, eating and smoking can't be told apart
MOVEMENTS = {
    "drink": movement_model.HAND_TO_MOUTH,
    "eat": movement_model.HAND_TO_MOUTH,
    "smoke": movement_model.HAND_TO_MOUTH,
    "brush_hair": movement_model.COMBING,
    "wave": movement_model.WAVING,
}
MOMENTS = 4  # of each clip learned from, spread evenly: a long clip counts no more than a short one
SPLITS = 3
PER = 25  # clips of each class in the library
FALSE = (0.005, 0.01, 0.02, 0.05)  # shares of the other clips at which recall is told


def development(dataset: Path) -> list[tuple[str, str, Path]]:
    """(class, film, video) of every development clip whose landmarks are there."""
    split = json.loads((HERE / "split.json").read_text())
    allowed = set(split["dev"]) - set(split["test"])
    found = []
    for video in sorted((dataset / "videos").glob("*/*.avi")):
        label = video.parent.name
        film = hmdb.parse(video.stem, label)["source"]
        if film in allowed and (dataset / "landmarks" / label / video.stem).is_dir():
            found.append((label, film, video))
    return found


def watch(dataset: Path, cache: Path, part: int, of: int) -> None:
    cv2.setNumThreads(1)
    model = VideoModel(Head((OTHER,), np.zeros((1, 600)), np.zeros(1)))
    started = time.time()
    clips = development(dataset)[part::of]
    for label, film, video in clips:
        out = cache / label / f"{video.stem}.npz"
        if out.exists():
            continue
        found = look(dataset / "landmarks" / label / video.stem / "landmarks.npz", video, model)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, film=film, **found)
    print(f"part {part}: {len(clips)} clips in {time.time() - started:.0f} s", flush=True)


def look(landmarks: Path, video: Path, model: VideoModel) -> dict:
    """What both paths would have to go on in one clip."""
    clip = ClipLandmarks.load(landmarks)
    answered, answers = video_actions.watch(video, clip, model)
    return {
        "looks": LONGEST,  # which answers there are depends on it
        "answers": answers.astype(np.float16),
        "answered": answered,
        "movement": rows(clip).astype(np.float32),
    }


def read(cache: Path) -> list[dict]:
    found = []
    for path in sorted(cache.glob("*/*.npz")):
        with np.load(path) as kept:
            if "looks" not in kept or kept["looks"] != LONGEST:
                raise SystemExit(f"{path} was watched in another way. Watch the clips again")
            answers = kept["answers"].astype(np.float32)
            found.append(
                {
                    "label": path.parent.name,
                    "name": path.stem,
                    "source": str(kept["film"]),
                    "pictures": squash(answers) if len(answers) else answers.reshape(0, 600),
                    "answered": kept["answered"],
                    "movement": kept["movement"],
                }
            )
    return found


def samples(clips: list[dict], what: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    """A few moments of each clip, weighing as much together as another clip's."""
    x, labels, weights = [], [], []
    for clip in clips:
        count = len(clip[what])
        if not count:
            continue
        chosen = np.unique(np.linspace(0, count - 1, min(MOMENTS, count)).round().astype(int))
        x.append(clip[what][chosen])
        labels += [clip["label"]] * len(chosen)
        weights += [1 / len(chosen)] * len(chosen)
    return np.concatenate(x), labels, np.array(weights)


def teach_head(clips: list[dict]) -> Head:
    x, labels, weights = samples(clips, "pictures")
    scaler = StandardScaler().fit(x)
    found = LogisticRegression(alpha=333, max_iter=500, class_weight="balanced").fit(
        scaler.transform(x), labels, sample_weight=weights
    )
    steep = found.coef_ / scaler.scale_
    return Head(
        tuple(KINDS.get(label, OTHER) for label in found.classes_),
        steep,
        found.intercept_ - steep @ scaler.mean_,
    )


def teach_forest(clips: list[dict]) -> MovementModel:
    x, labels, weights = samples(clips, "movement")
    found = RandomForestClassifier(
        40, min_samples_leaf=20, max_features="sqrt", class_weight="balanced", random_state=0,
        n_jobs=4,
    ).fit(x, [MOVEMENTS.get(label, OTHER) for label in labels], sample_weight=weights)  # fmt: skip
    trees = tuple(Tree.grown(estimator.tree_) for estimator in found.estimators_)
    return MovementModel(tuple(str(kind) for kind in found.classes_), trees)


def most(clips: list[dict], what: str, model, kinds: list[str]) -> np.ndarray:
    """The highest score each clip ever reaches, by kind. 0 for a clip with nothing to go on."""
    found = np.zeros((len(clips), len(kinds)))
    for i, clip in enumerate(clips):
        for row in clip[what]:
            if what == "pictures":
                scores = model.of(row)
            else:
                values = row.astype(np.float32)
                shares = np.mean([tree.leaf(values) for tree in model.trees], axis=0)
                scores = dict(zip(model.kinds, shares, strict=True))
            found[i] = np.maximum(found[i], [scores[kind] for kind in kinds])
    return found


def scored(truth: np.ndarray, score: np.ndarray) -> dict:
    others = np.sort(score[~truth])[::-1]
    recall = [float((score[truth] > others[int(share * len(others))]).mean()) for share in FALSE]
    return {"auroc": float(roc_auc_score(truth, score)), "recall": recall}


def learn(cache: Path, out: Path, save: bool, folds_dir: Path | None) -> None:
    clips = read(cache)
    labels = np.array([clip["label"] for clip in clips])
    sources = [hmdb_clip(clip) for clip in clips]
    parts = (
        ("pictures", teach_head, KINDS),
        ("movement", teach_forest, MOVEMENTS),
    )
    results: dict = {what: {} for what, _, _ in parts}
    for split in range(SPLITS):
        folds = hmdb.source_folds(sources, seed=split)
        for what, teach, names in parts:
            kinds = sorted(set(names.values()))
            scores = np.zeros((len(clips), len(kinds)))
            for number, films in enumerate(folds):
                held = [i for i, clip in enumerate(clips) if clip["source"] in films]
                model = teach([clip for clip in clips if clip["source"] not in films])
                scores[held] = most([clips[i] for i in held], what, model, kinds)
                if folds_dir is not None and split == 0:
                    folder = folds_dir / str(number)
                    folder.mkdir(parents=True, exist_ok=True)
                    name = video_actions.HEAD if what == "pictures" else movement_model.PATH
                    (folder / name.name).write_text(json.dumps(model.to_dict()) + "\n")
            for at, kind in enumerate(kinds):
                truth = np.array([names.get(label) == kind for label in labels])
                results[what].setdefault(kind, []).append(scored(truth, scores[:, at]))
        if folds_dir is not None and split == 0:
            unseen = {film: number for number, films in enumerate(folds) for film in sorted(films)}
            (folds_dir / "films.json").write_text(json.dumps(unseen, indent=1) + "\n")
    report = {
        "clips": dict(Counter(labels.tolist())),
        "films": len({clip["source"] for clip in clips}),
        "false_alarm_shares": FALSE,
        "note": "Each clip scored by models taught without its film. Development clips only.",
    }
    for what, found in results.items():
        report[what] = {
            kind: {
                "auroc": round(float(np.mean([r["auroc"] for r in runs])), 3),
                "recall": np.mean([r["recall"] for r in runs], axis=0).round(3).tolist(),
                "recall_spread": np.std([r["recall"] for r in runs], axis=0).round(3).tolist(),
            }
            for kind, runs in found.items()
        }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if save:
        video_actions.HEAD.write_text(json.dumps(teach_head(clips).to_dict()) + "\n")
        movement_model.PATH.write_text(json.dumps(teach_forest(clips).to_dict()) + "\n")


def others(clips: list[dict]) -> dict[str, list[Example]]:
    """What activities taught at home are told from, made of these clips: of each class, one from
    every film in turn until there are PER, and MOMENTS of each."""
    classes: dict[str, dict[str, list[dict]]] = {}
    for clip in clips:
        if len(clip["pictures"]):
            classes.setdefault(clip["label"], {}).setdefault(clip["source"], []).append(clip)
    found = {}
    for label, by_film in sorted(classes.items()):
        turns = zip_longest(*(by_film[film] for film in sorted(by_film)))
        found[label] = [
            Example(custom.OTHER, f"film {clip['source']}", moments(clip["pictures"]), True)
            for clip in [clip for turn in turns for clip in turn if clip is not None][:PER]
        ]
    return found


def moments(seen: np.ndarray) -> np.ndarray:
    count = len(seen)
    return seen[np.unique(np.linspace(0, count - 1, min(MOMENTS, count)).round().astype(int))]


def library(cache: Path) -> None:
    """Write the package's own. The same whenever it is made from the same cache."""
    found = others(read(cache))
    clips = [(kind, clip) for kind, of_kind in found.items() for clip in of_kind]
    np.savez_compressed(
        custom.LIBRARY,
        seen=np.concatenate([clip.features for _, clip in clips]).astype(np.float16),
        clip=np.repeat(np.arange(len(clips)), [len(c.features) for _, c in clips]).astype(np.int16),
        kind=np.array([kind for kind, _ in clips]),
        film=np.array([clip.session.removeprefix("film ") for _, clip in clips]),
    )
    size = custom.LIBRARY.stat().st_size / 1e6
    print(f"{len(clips)} clips of {len(found)} classes, {size:.1f} MB")


def hmdb_clip(clip: dict):
    """What `hmdb.source_folds` looks at."""
    return argparse.Namespace(label=clip["label"], source=clip["source"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    watching = commands.add_parser("watch")
    watching.add_argument("dataset", type=Path)
    watching.add_argument("cache", type=Path)
    watching.add_argument("--part", type=int, default=0)
    watching.add_argument("--of", type=int, default=1)
    learning = commands.add_parser("learn")
    learning.add_argument("cache", type=Path)
    learning.add_argument("--out", type=Path, required=True)
    learning.add_argument("--save", action="store_true")
    learning.add_argument("--folds", type=Path)
    commands.add_parser("library").add_argument("cache", type=Path)
    options = parser.parse_args()
    if options.command == "watch":
        watch(options.dataset, options.cache, options.part, options.of)
    elif options.command == "library":
        library(options.cache)
    else:
        learn(options.cache, options.out, options.save, options.folds)


if __name__ == "__main__":
    main()
