"""Decide whether a known person is moving like themselves or copying someone else.

Matching another person's style isn't enough: people who aren't copying anyone match somebody
surprisingly often. So it must also be unusual for the person, and well within what is usual for
whoever they seem to be copying. The limits were chosen on UTD-MHAD to avoid accusing people who
are just being themselves; see the README.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .classifier import Prediction

OWN = "own"  # their usual way
COPYING = "copying"
DIFFERENT = "different"  # not their usual way, nor clearly anyone else's
UNCLEAR = "unclear"
NO_BASELINE = "no_baseline"  # we have never recorded their own way of doing this

MIN_CONFIDENCE = 0.6
MIN_UNUSUAL = 0.8  # strangeness for the person; 1 is the edge of what is usual for them
MAX_TARGET = 1.0  # strangeness for the person being copied
CLEARLY_DIFFERENT = 1.25


@dataclass(frozen=True)
class Verdict:
    kind: str
    target: str | None = None  # who is being copied


def judge(prediction: Prediction, person: str) -> Verdict:
    """Judge one window of movement by a person whose identity is known."""
    odd = prediction.strangeness
    if person not in odd:
        return Verdict(NO_BASELINE)
    closest, confidence = max(prediction.scores.items(), key=lambda item: item[1])
    if (
        closest != person
        and confidence >= MIN_CONFIDENCE
        and odd[person] > MIN_UNUSUAL
        and odd[closest] <= MAX_TARGET
        and odd[closest] < odd[person]
    ):
        return Verdict(COPYING, closest)
    if odd[person] > CLEARLY_DIFFERENT:
        return Verdict(DIFFERENT)
    return Verdict(OWN if closest == person else UNCLEAR)


def overall(predictions: Sequence[Prediction], person: str) -> Verdict:
    """The verdict that most windows agree on, or UNCLEAR."""
    if not predictions:
        return Verdict(UNCLEAR)
    [(verdict, votes)] = Counter(judge(p, person) for p in predictions).most_common(1)
    return verdict if votes > len(predictions) / 2 else Verdict(UNCLEAR)
