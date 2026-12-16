"""Learn how each person does an activity, from movement alone.

The model must not recognise someone by their build, or a person copying another could never
match them. Positions and distances give build away: on UTD-MHAD (8 people, 27 actions) they
name the person 73% of the time from a *different* action. The proportions used here drop that to
35% (12% is chance), and still name the right person 89% of the time from the same action.
"""

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np

from .classifier import (
    FORMAT,
    MIN_CLIPS,
    SPARSE,
    UNSURE,
    Classifier,
    Example,
    Prediction,
    TrainingError,
    choose_cutoff,
    clip_label,
    confusion_table,
    cross_validate,
    single_session_labels,
)
from .features import SIGNALS, statistic

MAX_MISTAKEN = 0.1  # share of clips that may be credited to the wrong person
JITTER = 0.03  # shoulder widths

# Fingers are left out: whether they are detected depends on the camera more than the person.
BODY = [name for name in SIGNALS if not name.endswith(("spread", "pinch"))]
WRISTS = [name for name in SIGNALS if "wrist" in name]


def style_features(features: np.ndarray) -> np.ndarray:
    """Turn movement features into proportions that don't depend on someone's build."""
    if not len(features):
        return features
    deviation = statistic(features, "deviation", BODY)
    wrists = statistic(features, "deviation", WRISTS).sum(axis=1, keepdims=True)
    return np.concatenate(
        [
            deviation / (wrists + JITTER),  # which parts move, and in which direction
            statistic(features, "speed", BODY) / (deviation + JITTER),  # tempo
            statistic(features, "frequency", BODY),
            statistic(features, "rhythm", BODY),
        ],
        axis=1,
    )


@dataclass
class Traits:
    """A way of moving in plain terms, to explain a match. Not used for recognition."""

    hand: str  # "left", "right" or "both"
    direction: str  # "up and down", "side to side" or "diagonal"
    strokes_per_second: float | None  # None if there is no steady rhythm
    stroke_length: float  # in shoulder widths
    hand_height: float  # in shoulder widths above the nose; negative is below


def describe(features: np.ndarray) -> Traits:
    """Summarise windows of movement."""

    def typical(name: str, side: str) -> np.ndarray:
        signals = [f"{side}_wrist_x", f"{side}_wrist_y"]
        return np.median(statistic(features, name, signals), axis=0)

    movement = {side: float(np.hypot(*typical("deviation", side))) for side in ("left", "right")}
    main, other = sorted(movement, key=movement.get, reverse=True)
    sideways, upright = typical("deviation", main)
    axis = int(upright > sideways)
    if max(sideways, upright) > 2 * min(sideways, upright):
        direction = ("side to side", "up and down")[axis]
    else:
        direction = "diagonal"
    steady = typical("rhythm", main)[axis] >= 0.5
    reach = typical("high", main) - typical("low", main)
    return Traits(
        hand="both" if movement[other] > 0.6 * movement[main] else main,
        direction=direction,
        strokes_per_second=round(float(typical("frequency", main)[axis]), 1) if steady else None,
        stroke_length=round(float(np.hypot(*reach)), 2),
        hand_height=round(float(-typical("mean", main)[1]), 2),
    )


@dataclass
class StyleReport:
    """How well movement alone names the person, on clips the model was not trained on."""

    tested_on: str  # "new sessions" or "new clips"
    clips: int
    recognised: int
    mistaken: int  # credited to someone else
    cutoff: float
    people: list[str]
    confusion: dict[str, dict[str, int]]
    traits: dict[str, dict]
    warnings: list[str]


class StyleModel:
    """One classifier per activity. Labels are people."""

    def __init__(self, classifiers: dict[str, Classifier]):
        self.format = FORMAT
        self.classifiers = classifiers

    def predict(self, activity: str, features: np.ndarray) -> list[Prediction] | None:
        """Takes the output of features.windows(). None if this activity has no styles."""
        classifier = self.classifiers.get(activity)
        return classifier.predict(style_features(features)) if classifier else None

    def save(self, path: Path) -> None:
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "StyleModel | None":
        """Only load files this program wrote: the format can run code. None if outdated."""
        try:
            model = joblib.load(path)
        except (AttributeError, ImportError):
            return None
        return model if getattr(model, "format", None) == FORMAT else None


def train_styles(
    activities: dict[str, list[Example]],
) -> tuple[StyleModel, dict[str, StyleReport], dict[str, str]]:
    """Train each activity that enough people have recorded.

    Example labels are people, and features come straight from features.windows().
    Returns the model, a report per activity, and why any activity was left out.
    """
    classifiers, reports, left_out = {}, {}, {}
    for activity, examples in sorted(activities.items()):
        try:
            classifiers[activity], reports[activity] = _train_activity(examples)
        except TrainingError as problem:
            left_out[activity] = str(problem)
    return StyleModel(classifiers), reports, left_out


def _train_activity(examples: list[Example]) -> tuple[Classifier, StyleReport]:
    usable = [e for e in examples if len(e.features)]
    counts = Counter(e.label for e in usable)
    people = sorted(name for name, count in counts.items() if count >= MIN_CLIPS)
    if len(people) < 2:
        raise TrainingError(
            f"Needs at least {MIN_CLIPS} usable clips from each of 2 people,"
            f" and has them from {len(people)}"
        )
    usable = [e for e in usable if e.label in people]
    styled = [Example(e.label, e.session, style_features(e.features)) for e in usable]

    def is_alarm(example: Example, said: str) -> bool:
        return said not in (example.label, UNSURE)

    single = single_session_labels(styled)
    results = cross_validate(styled, by_session=not single, caution=SPARSE)
    cutoff = choose_cutoff(results, is_alarm, MAX_MISTAKEN * len(styled))
    confusion = confusion_table(results, cutoff)
    warnings = []
    if single:
        warnings.append(
            "Accuracy is likely too high: some people have only one session, so the model may be"
            " recognising that day's setup rather than their style"
        )
    report = StyleReport(
        tested_on="new clips" if single else "new sessions",
        clips=len(styled),
        recognised=sum(confusion[name][name] for name in people),
        mistaken=sum(is_alarm(e, clip_label(said, cutoff)) for e, said in results),
        cutoff=cutoff,
        people=people,
        confusion=confusion,
        traits={
            name: asdict(describe(np.concatenate([e.features for e in usable if e.label == name])))
            for name in people
        },
        warnings=warnings,
    )
    return Classifier(styled, cutoff, SPARSE), report
