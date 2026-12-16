"""Pack trained models and enrolled faces to run on a device with no server.

A bundle is plain numbers and JSON. Unlike the files written by Classifier.save(), opening one
can't run code, and it needs neither scikit-learn nor the version it was trained with.

It holds people's names, face measurements and movement data, so treat it as personal data:
deleting someone from the dashboard does not reach bundles already copied to a device.
"""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .classifier import FORMAT, Classifier
from .style import StyleModel, Traits


class BundleError(Exception):
    """The bundle is missing, damaged or from another version."""


@dataclass
class Bundle:
    activity: Classifier
    styles: StyleModel
    gallery: dict[int, np.ndarray]
    names: dict[int, str]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        classifiers = {"activity": self.activity, **_numbered(self.styles.classifiers)}
        info = {
            "format": FORMAT,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "names": {str(person): name for person, name in self.names.items()},
            "classifiers": {key: _pack(key, c, arrays) for key, c in classifiers.items()},
            "styles": list(self.styles.classifiers),
            "traits": {
                activity: {person: asdict(traits) for person, traits in people.items()}
                for activity, people in self.styles.traits.items()
            },
            "faces": [str(person) for person in self.gallery],
        }
        for person, embeddings in self.gallery.items():
            arrays[f"face/{person}"] = embeddings
        for path in (folder / "numbers.npz", folder / "bundle.json"):
            path.touch(mode=0o600)
        np.savez_compressed(folder / "numbers.npz", **arrays)
        (folder / "bundle.json").write_text(json.dumps(info, indent=1))

    @classmethod
    def load(cls, folder: Path) -> "Bundle":
        try:
            info = json.loads((folder / "bundle.json").read_text())
            if info["format"] != FORMAT:
                raise BundleError("This bundle is from another version. Export it again")
            with np.load(folder / "numbers.npz", allow_pickle=False) as data:
                arrays = dict(data)
            classifiers = {
                key: _unpack(key, about, arrays) for key, about in info["classifiers"].items()
            }
            traits = {
                activity: {person: Traits(**found) for person, found in people.items()}
                for activity, people in info["traits"].items()
            }
            styles = {name: classifiers[f"style{i}"] for i, name in enumerate(info["styles"])}
            return cls(
                classifiers["activity"],
                StyleModel(styles, traits),
                {int(person): arrays[f"face/{person}"] for person in info["faces"]},
                {int(person): name for person, name in info["names"].items()},
            )
        except (OSError, KeyError, ValueError, TypeError) as error:
            raise BundleError(f"Could not read the bundle in {folder}") from error


class Forest:
    """Predicts exactly like the scikit-learn forest it was copied from."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.arrays = arrays
        self.roots, self.left, self.right, self.feature, self.threshold, self.votes = (
            arrays[name] for name in ("roots", "left", "right", "feature", "threshold", "votes")
        )

    @classmethod
    def copy(cls, forest) -> "Forest":
        trees = [tree.tree_ for tree in forest.estimators_]
        roots = np.cumsum([0] + [tree.node_count for tree in trees[:-1]])

        def joined(name: str) -> np.ndarray:
            return np.concatenate([getattr(tree, name) for tree in trees])

        def children(name: str) -> np.ndarray:
            # Point into the joined arrays. A leaf points to itself.
            found = []
            for root, tree in zip(roots, trees, strict=True):
                child = getattr(tree, name)
                found.append(np.where(child < 0, np.arange(len(child)), child) + root)
            return np.concatenate(found)

        votes = joined("value")[:, 0]
        return cls(
            {
                "roots": roots.astype(np.int32),
                "left": children("children_left").astype(np.int32),
                "right": children("children_right").astype(np.int32),
                "feature": np.maximum(joined("feature"), 0).astype(np.int32),
                "threshold": joined("threshold"),
                "votes": votes / votes.sum(axis=1, keepdims=True),
            }
        )

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        rows = np.arange(len(x))[:, None]
        node = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        while True:
            goes_left = x[rows, self.feature[node]] <= self.threshold[node]
            following = np.where(goes_left, self.left[node], self.right[node])
            if np.array_equal(following, node):
                return self.votes[node].mean(axis=1)
            node = following


def _numbered(classifiers: dict[str, Classifier]) -> dict[str, Classifier]:
    return {f"style{i}": classifier for i, classifier in enumerate(classifiers.values())}


def _pack(key: str, classifier: Classifier, arrays: dict[str, np.ndarray]) -> dict:
    forest = classifier.forest
    copied = forest if isinstance(forest, Forest) else Forest.copy(forest)
    for name, array in copied.arrays.items():
        arrays[f"{key}/forest/{name}"] = array
    for name in ("mean", "spread", "known"):
        arrays[f"{key}/{name}"] = getattr(classifier, name)
    arrays[f"{key}/owners"] = np.array(
        [classifier.labels.index(owner) for owner in classifier.owners], np.int32
    )
    return {
        "labels": classifier.labels,
        "background": sorted(classifier.background),
        "cutoff": classifier.cutoff,
        "limit": classifier.limit,
        "usual": classifier.usual,
    }


def _unpack(key: str, about: dict, arrays: dict[str, np.ndarray]) -> Classifier:
    classifier = Classifier.__new__(Classifier)
    classifier.format = FORMAT
    classifier.labels = about["labels"]
    classifier.background = set(about["background"])
    classifier.cutoff, classifier.limit = about["cutoff"], about["limit"]
    classifier.usual = about["usual"]
    for name in ("mean", "spread", "known"):
        setattr(classifier, name, arrays[f"{key}/{name}"])
    classifier.owners = np.array(about["labels"])[arrays[f"{key}/owners"]]
    prefix = f"{key}/forest/"
    classifier.forest = Forest(
        {name.removeprefix(prefix): a for name, a in arrays.items() if name.startswith(prefix)}
    )
    return classifier
