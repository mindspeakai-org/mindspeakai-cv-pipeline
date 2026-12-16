"""Learn activities from recorded clips, and recognise them in new movement."""

from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .features import Track, windows
from .landmarks import ClipLandmarks

FORMAT = 1  # raise when features change, so old models are retrained rather than misread
MIN_CLIPS = 5
MAX_FOLDS = 5
CUTOFFS = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
DEFAULT_CUTOFF = 0.55
MAX_FALSE_ALARMS = 0.05  # share of background clips that may be reported as an activity
MIN_LEAF = 5  # windows behind each vote; on public clips this cut false alarms about tenfold
NOVELTY_PERCENTILE = 99
MIN_SPREAD = 0.05  # keeps near-constant features from exaggerating tiny differences

UNSURE = "unsure"


class TrainingError(Exception):
    """There isn't enough data to train. The message says what is missing."""


@dataclass
class Example:
    """One recorded clip."""

    activity: str
    background: bool
    session: Hashable
    features: np.ndarray  # (windows, features)

    @classmethod
    def from_clip(
        cls, clip: ClipLandmarks, activity: str, background: bool, session: Hashable
    ) -> "Example":
        return cls(activity, background, session, windows(Track.from_clip(clip)))


@dataclass
class Prediction:
    label: str  # an activity, or UNSURE
    confidence: float
    scores: dict[str, float]
    familiar: bool  # False if this movement is unlike anything recorded


def _apply_cutoff(prediction: Prediction, cutoff: float) -> Prediction:
    sure = prediction.familiar and prediction.confidence >= cutoff
    return prediction if sure else replace(prediction, label=UNSURE)


class ActivityModel:
    def __init__(self, examples: list[Example], cutoff: float = DEFAULT_CUTOFF):
        self.cutoff = cutoff
        x = np.concatenate([e.features for e in examples])
        y = np.concatenate([[e.activity] * len(e.features) for e in examples])
        self.format = FORMAT
        self.background = {e.activity for e in examples if e.background}
        self.forest = ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=MIN_LEAF, class_weight="balanced", random_state=0
        ).fit(x, y)
        self.labels = [str(label) for label in self.forest.classes_]

        self.mean = x.mean(axis=0)
        self.spread = np.maximum(x.std(axis=0), MIN_SPREAD)
        self.known = self._scale(x)
        self.limit = self._usual_distance(examples)

    def _usual_distance(self, examples: list[Example]) -> float:
        """How far a genuine clip sits from the closest clip recorded at another time."""
        clips = np.concatenate([[i] * len(e.features) for i, e in enumerate(examples)])
        distances = []
        for i, example in enumerate(examples):
            others = [j for j, e in enumerate(examples) if e.session != example.session]
            if not any(examples[j].activity == example.activity for j in others):
                others = [j for j in range(len(examples)) if j != i]
            distances.append(_nearest(self.known[clips == i], self.known[np.isin(clips, others)]))
        return float(np.percentile(np.concatenate(distances), NOVELTY_PERCENTILE))

    def _scale(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.spread

    def predict(self, x: np.ndarray) -> list[Prediction]:
        """One prediction per window."""
        distances = _nearest(self._scale(x), self.known)
        predictions = []
        for row, distance in zip(self.forest.predict_proba(x), distances, strict=True):
            familiar = bool(distance <= self.limit)
            scores = {name: float(p) for name, p in zip(self.labels, row, strict=True)}
            label, confidence = max(scores.items(), key=lambda item: item[1])
            if label in self.background:
                # Torn between two kinds of background is still certain it's background.
                confidence = sum(scores[name] for name in self.background if name in scores)
            prediction = Prediction(label, confidence, scores, familiar)
            predictions.append(_apply_cutoff(prediction, self.cutoff))
        return predictions

    def save(self, path: Path) -> None:
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "ActivityModel | None":
        """Only load files this program wrote: the format can run code. None if outdated."""
        try:
            model = joblib.load(path)
        except (AttributeError, ImportError):  # written by an older version of this package
            return None
        return model if getattr(model, "format", None) == FORMAT else None


def _nearest(x: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Distance from each row of x to its closest row in known."""
    squared = (x**2).sum(axis=1)[:, None] + (known**2).sum(axis=1) - 2 * x @ known.T
    return np.sqrt(np.maximum(squared.min(axis=1), 0) / x.shape[1])


@dataclass
class Report:
    """How the model does on clips it was not trained on."""

    tested_on: str  # "new sessions", or "new clips" when there is only one session to learn from
    activities: int  # clips of an activity
    recognised: int  # of those, how many were named correctly
    backgrounds: int  # clips of background movement
    false_alarms: int  # of those, how many were reported as an activity
    cutoff: float  # confidence needed to name anything
    labels: list[str]
    confusion: dict[str, dict[str, int]]  # actual -> reported -> clips
    activity_clips: dict[str, int]
    warnings: list[str]


def train(examples: list[Example]) -> tuple[ActivityModel, Report]:
    """Train on every clip, and report accuracy measured on held-out clips."""
    warnings = []
    usable = [e for e in examples if len(e.features)]
    if len(usable) < len(examples):
        skipped = len(examples) - len(usable)
        warnings.append(f"{skipped} clips were skipped: too short, or the body was hidden")

    counts = Counter(e.activity for e in usable)
    for name in sorted(n for n, count in counts.items() if count < MIN_CLIPS):
        warnings.append(f"{name} was left out: it has {counts[name]} clips and needs {MIN_CLIPS}")
        usable = [e for e in usable if e.activity != name]
    labels = sorted({e.activity for e in usable})
    if not any(not e.background for e in usable):
        raise TrainingError(
            ". ".join([f"Record at least {MIN_CLIPS} usable clips of an activity first", *warnings])
        )
    if len(labels) < 2:
        raise TrainingError(
            f"Record at least {MIN_CLIPS} usable clips of something else to compare {labels[0]}"
            " with, such as sitting still or scratching your head"
        )
    if not any(e.background for e in usable):
        warnings.append(
            "There are no background clips, so everyday movement may be mistaken for an activity"
        )

    report, cutoff = evaluate(usable, labels)
    report.warnings = warnings + report.warnings
    return ActivityModel(usable, cutoff), report


def evaluate(examples: list[Example], labels: list[str]) -> tuple[Report, float]:
    """Cross-validate, and pick how confident the model must be to speak up.

    Whole sessions are held out when possible. Clips from one sitting look alike, so testing on
    the same sitting flatters the model. Picking the cutoff on the same held-out clips flatters
    it slightly too, but it is a single number.
    """
    warnings = []
    sessions = {name: {e.session for e in examples if e.activity == name} for name in labels}
    single = [name for name in labels if len(sessions[name]) < 2]
    if single:
        warnings.append(
            "Accuracy is likely too high: it was tested on sessions the model had already seen."
            f" Record a second session of {', '.join(single)}"
        )
    groups = [i if single else e.session for i, e in enumerate(examples)]

    held_out_predictions = []
    for held_out in _folds(examples, groups, labels):
        kept = [e for e, group in zip(examples, groups, strict=True) if group not in held_out]
        model = ActivityModel(kept, cutoff=0)
        held_out_predictions += [
            (example, model.predict(example.features))
            for example, group in zip(examples, groups, strict=True)
            if group in held_out
        ]
    cutoff = _choose_cutoff(held_out_predictions)
    confusion = {name: dict.fromkeys([*labels, UNSURE], 0) for name in labels}
    for example, predictions in held_out_predictions:
        confusion[example.activity][clip_label(predictions, cutoff)] += 1

    background = {e.activity for e in examples if e.background}
    report = Report(
        tested_on="new clips" if single else "new sessions",
        activities=sum(not e.background for e in examples),
        recognised=sum(confusion[name][name] for name in labels if name not in background),
        backgrounds=sum(e.background for e in examples),
        false_alarms=sum(
            confusion[name][other]
            for name in background
            for other in labels
            if other not in background
        ),
        cutoff=cutoff,
        labels=labels,
        confusion=confusion,
        activity_clips=dict(Counter(e.activity for e in examples)),
        warnings=warnings,
    )
    return report, cutoff


def _choose_cutoff(results: list[tuple[Example, list[Prediction]]]) -> float:
    """The strictest cutoff that costs almost no recognition, within the false alarm budget."""
    background = {e.activity for e, _ in results if e.background}
    options = []
    for cutoff in CUTOFFS:
        said = [(example, clip_label(predictions, cutoff)) for example, predictions in results]
        hits = sum(label == e.activity for e, label in said if not e.background)
        alarms = sum(label not in background | {UNSURE} for e, label in said if e.background)
        options.append((cutoff, hits, alarms))
    budget = MAX_FALSE_ALARMS * sum(e.background for e, _ in results)
    allowed = [option for option in options if option[2] <= budget]
    if not allowed:
        return CUTOFFS[-1]
    most = max(hits for _, hits, _ in allowed)
    return max(cutoff for cutoff, hits, _ in allowed if hits >= 0.95 * most)


def clip_label(predictions: list[Prediction], cutoff: float = 0) -> str:
    """What most windows in a clip say. Ties and disagreement count as unsure."""
    votes = Counter(_apply_cutoff(p, cutoff).label for p in predictions)
    [(label, votes)] = votes.most_common(1)
    return label if votes > len(predictions) / 2 else UNSURE


def _folds(examples: list[Example], groups: list, labels: list[str]) -> list[set]:
    """Split groups so each activity is spread over the folds and never wholly held out."""
    folds: list[set] = [set() for _ in range(MAX_FOLDS)]
    placed: set = set()
    for name in labels:
        own = dict.fromkeys(g for e, g in zip(examples, groups, strict=True) if e.activity == name)
        for position, group in enumerate(g for g in own if g not in placed):
            folds[position % MAX_FOLDS].add(group)
            placed.add(group)
    return [fold for fold in folds if fold]
