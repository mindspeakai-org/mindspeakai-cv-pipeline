"""Learn which activity someone is doing from recorded clips."""

from collections import Counter
from dataclasses import dataclass

from .classifier import (
    MIN_CLIPS,
    UNSURE,
    Classifier,
    Example,
    TrainingError,
    choose_cutoff,
    clip_label,
    confusion_table,
    cross_validate,
    single_session_labels,
)

MAX_FALSE_ALARMS = 0.05  # share of background clips that may be reported as an activity


@dataclass
class Report:
    """How the activity model does on clips it was not trained on."""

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


def train(examples: list[Example], fit=Classifier) -> tuple[Classifier, Report]:
    """Train on every clip, and report accuracy measured on held-out clips. `fit` makes a model of
    examples and a cutoff: the forest on how somebody moves, unless another is given."""
    warnings = []
    usable = [e for e in examples if len(e.features)]
    if len(usable) < len(examples):
        skipped = len(examples) - len(usable)
        warnings.append(f"{skipped} clips were skipped: too short, or the body was hidden")

    counts = Counter(e.label for e in usable)
    for name in sorted(n for n, count in counts.items() if count < MIN_CLIPS):
        warnings.append(f"{name} was left out: it has {counts[name]} clips and needs {MIN_CLIPS}")
        usable = [e for e in usable if e.label != name]
    labels = sorted({e.label for e in usable})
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

    report, cutoff = evaluate(usable, fit)
    report.warnings = warnings + report.warnings
    return fit(usable, cutoff), report


def evaluate(examples: list[Example], fit=Classifier) -> tuple[Report, float]:
    """Cross-validate, and pick how confident the model must be to speak up.

    Whole sessions are held out when possible. Clips from one sitting look alike, so testing on
    the same sitting flatters the model. Picking the cutoff on the same held-out clips flatters
    it slightly too, but it is a single number.
    """
    warnings = []
    single = single_session_labels(examples)
    if single:
        warnings.append(
            "Accuracy is likely too high: it was tested on sessions the model had already seen."
            f" Record a second session of {', '.join(single)}"
        )
    background = {e.label for e in examples if e.background}

    def is_alarm(example: Example, said: str) -> bool:
        return example.background and said not in background | {UNSURE}

    results = cross_validate(examples, not single, fit)
    backgrounds = sum(e.background for e in examples)
    cutoff = choose_cutoff(results, is_alarm, MAX_FALSE_ALARMS * backgrounds)
    confusion = confusion_table(results, cutoff)
    report = Report(
        tested_on="new clips" if single else "new sessions",
        activities=len(examples) - backgrounds,
        recognised=sum(confusion[name][name] for name in confusion if name not in background),
        backgrounds=backgrounds,
        false_alarms=sum(is_alarm(e, clip_label(said, cutoff)) for e, said in results),
        cutoff=cutoff,
        labels=list(confusion),
        confusion=confusion,
        activity_clips=dict(Counter(e.label for e in examples)),
        warnings=warnings,
    )
    return report, cutoff
