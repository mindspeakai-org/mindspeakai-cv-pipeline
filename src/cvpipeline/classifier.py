"""Tell kinds of movement apart, and say "unsure" when that isn't possible.

Used for which activity this is (activity.py) and whose way of doing it (style.py).
"""

from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

FORMAT = 3  # raise when features change, so old models are retrained rather than misread
MIN_CLIPS = 5
MAX_FOLDS = 5
CUTOFFS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
DEFAULT_CUTOFF = 0.55
NOVELTY_PERCENTILE = 99
MIN_SPREAD = 0.05  # keeps near-constant features from exaggerating tiny differences

UNSURE = "unsure"


class TrainingError(Exception):
    """There isn't enough data to train. The message says what is missing."""


@dataclass(frozen=True)
class Caution:
    """How much evidence a classifier wants. More means fewer mistakes and more "unsure"."""

    min_leaf: int  # windows behind each vote
    novelty_slack: float  # how far beyond the usual distance still counts as familiar


# Plenty of clips, and false alarms are the main worry: on public clips this cut them tenfold.
STRICT = Caution(min_leaf=5, novelty_slack=1.0)
# For the few clips each person has of one activity. STRICT starves on those: on UTD-MHAD it
# almost always answered "unsure".
SPARSE = Caution(min_leaf=1, novelty_slack=1.25)


@dataclass
class Example:
    """One recorded clip."""

    label: str
    session: Hashable
    features: np.ndarray  # (windows, features)
    background: bool = False


@dataclass
class Prediction:
    label: str  # or UNSURE
    confidence: float
    scores: dict[str, float]
    familiar: bool  # False if this movement is unlike anything recorded
    # How far this is from each label's own clips. 1 is as far as that label's clips usually get
    # from each other, so above 1 is unusual for them.
    strangeness: dict[str, float] = field(default_factory=dict)


def _apply_cutoff(prediction: Prediction, cutoff: float) -> Prediction:
    sure = prediction.familiar and prediction.confidence >= cutoff
    return prediction if sure else replace(prediction, label=UNSURE)


class Classifier:
    def __init__(
        self, examples: list[Example], cutoff: float = DEFAULT_CUTOFF, caution: Caution = STRICT
    ):
        # Imported here so that a device, which never trains, doesn't need scikit-learn.
        from sklearn.ensemble import ExtraTreesClassifier

        self.cutoff = cutoff
        x = np.concatenate([e.features for e in examples])
        y = np.concatenate([[e.label] * len(e.features) for e in examples])
        self.format = FORMAT
        self.background = {e.label for e in examples if e.background}
        self.forest = ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=caution.min_leaf,
            class_weight="balanced",
            random_state=0,
        ).fit(x, y)
        self.labels = [str(label) for label in self.forest.classes_]

        self.mean = x.mean(axis=0)
        self.spread = np.maximum(x.std(axis=0), MIN_SPREAD)
        self.known = self._scale(x)
        self.limit = self._usual_distance(examples) * caution.novelty_slack
        self.owners = y
        self.usual = {label: self._usual_distance(examples, label) for label in self.labels}

    def _usual_distance(self, examples: list[Example], label: str | None = None) -> float:
        """How far a genuine clip sits from the closest one recorded at another time.

        With a label, only that label's clips are compared, with each other.
        """
        clips = np.concatenate([[i] * len(e.features) for i, e in enumerate(examples)])
        pool = [i for i, e in enumerate(examples) if label in (None, e.label)]
        distances = []
        for i in pool:
            others = [j for j in pool if examples[j].session != examples[i].session]
            if not any(examples[j].label == examples[i].label for j in others):
                others = [j for j in pool if j != i]
            if others:
                mine, rest = self.known[clips == i], self.known[np.isin(clips, others)]
                distances.append(_nearest(mine, rest))
        if not distances:
            return 0.0
        return float(np.percentile(np.concatenate(distances), NOVELTY_PERCENTILE))

    def _scale(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.spread

    def predict(self, x: np.ndarray) -> list[Prediction]:
        """One prediction per window."""
        scaled = self._scale(x)
        distances = _nearest(scaled, self.known)
        strangeness = {
            label: _nearest(scaled, self.known[self.owners == label]) / max(usual, 1e-6)
            for label, usual in self.usual.items()
        }
        predictions = []
        for i, (row, distance) in enumerate(
            zip(self.forest.predict_proba(x), distances, strict=True)
        ):
            familiar = bool(distance <= self.limit)
            scores = {name: float(p) for name, p in zip(self.labels, row, strict=True)}
            label, confidence = max(scores.items(), key=lambda item: item[1])
            if label in self.background:
                # Torn between two kinds of background is still certain it's background.
                confidence = sum(scores[name] for name in self.background if name in scores)
            odd = {name: float(values[i]) for name, values in strangeness.items()}
            prediction = Prediction(label, confidence, scores, familiar, odd)
            predictions.append(_apply_cutoff(prediction, self.cutoff))
        return predictions

    def save(self, path: Path) -> None:
        import joblib

        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "Classifier | None":
        """Only load files this program wrote: the format can run code. None if outdated."""
        import joblib

        try:
            model = joblib.load(path)
        except (AttributeError, ImportError):  # written by an older version of this package
            return None
        return model if getattr(model, "format", None) == FORMAT else None


def _nearest(x: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Distance from each row of x to its closest row in known."""
    squared = (x**2).sum(axis=1)[:, None] + (known**2).sum(axis=1) - 2 * x @ known.T
    return np.sqrt(np.maximum(squared.min(axis=1), 0) / x.shape[1])


Results = list[tuple[Example, list[Prediction]]]


def cross_validate(examples: list[Example], by_session: bool, fit=Classifier) -> Results:
    """Predict every clip with a model that never saw it, or its session if by_session. `fit`
    makes a model of examples and a cutoff."""
    labels = sorted({e.label for e in examples})
    groups = [e.session if by_session else i for i, e in enumerate(examples)]
    results = []
    for held_out in folds(examples, groups, labels):
        kept = [e for e, group in zip(examples, groups, strict=True) if group not in held_out]
        model = fit(kept, 0)
        results += [
            (example, model.predict(example.features))
            for example, group in zip(examples, groups, strict=True)
            if group in held_out
        ]
    return results


def single_session_labels(examples: list[Example]) -> list[str]:
    """Labels recorded in one sitting only, which can't be tested on a session of their own."""
    sessions: dict[str, set] = {}
    for example in examples:
        sessions.setdefault(example.label, set()).add(example.session)
    return sorted(label for label, found in sessions.items() if len(found) < 2)


def choose_cutoff(
    results: Results, is_alarm: Callable[[Example, str], bool], budget: float
) -> float:
    """The strictest cutoff that costs almost no recognition, with at most `budget` alarms."""
    options = []
    for cutoff in CUTOFFS:
        said = [(example, clip_label(predictions, cutoff)) for example, predictions in results]
        hits = sum(label == e.label for e, label in said if not e.background)
        options.append((cutoff, hits, sum(is_alarm(e, label) for e, label in said)))
    allowed = [option for option in options if option[2] <= budget]
    if not allowed:
        return CUTOFFS[-1]
    most = max(hits for _, hits, _ in allowed)
    return max(cutoff for cutoff, hits, _ in allowed if hits >= 0.95 * most)


def confusion_table(results: Results, cutoff: float) -> dict[str, dict[str, int]]:
    """Actual label -> reported label -> clips."""
    labels = sorted({e.label for e, _ in results})
    table = {name: dict.fromkeys([*labels, UNSURE], 0) for name in labels}
    for example, predictions in results:
        table[example.label][clip_label(predictions, cutoff)] += 1
    return table


def clip_label(predictions: list[Prediction], cutoff: float = 0) -> str:
    """What most windows in a clip say. Ties and disagreement count as unsure."""
    votes = Counter(_apply_cutoff(p, cutoff).label for p in predictions)
    [(label, votes)] = votes.most_common(1)
    return label if votes > len(predictions) / 2 else UNSURE


def folds(examples: list[Example], groups: list, labels: list[str]) -> list[set]:
    """Split groups so each label is spread over the folds and never wholly held out."""
    folds: list[set] = [set() for _ in range(MAX_FOLDS)]
    placed: set = set()
    for name in labels:
        own = dict.fromkeys(g for e, g in zip(examples, groups, strict=True) if e.label == name)
        for position, group in enumerate(g for g in own if g not in placed):
            folds[position % MAX_FOLDS].add(group)
            placed.add(group)
    return [fold for fold in folds if fold]
