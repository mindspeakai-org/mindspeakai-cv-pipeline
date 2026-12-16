"""Everything remembered about one camera: who is there, what they are doing, and how."""

from dataclasses import dataclass, field

import numpy as np

from .classifier import Classifier
from .extract import Detector, Frame
from .faces import FaceReader
from .identity import STRANGER, IdentityTracker
from .live import LiveRecognizer, LiveState
from .mimic import COPYING, Verdict
from .style import StyleModel, Traits, differences


@dataclass
class Change:
    """Something a person does differently while copying: a field of Traits."""

    trait: str
    now: str | float
    usual: str | float


@dataclass
class Moment:
    """What the camera shows right now. People are ids, as text where they label a style."""

    frame: Frame
    state: LiveState
    person: int | None  # from their face
    stranger: bool
    verdict: Verdict | None  # only for a known person doing a known activity
    changes: list[Change] = field(default_factory=list)


class Session:
    def __init__(self):
        self.detector = Detector()
        self.faces = FaceReader()
        self.identity = IdentityTracker()
        self.recognizer: LiveRecognizer | None = None

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self.detector.close()

    def see(
        self,
        image: np.ndarray,
        time_ms: int,
        activity: Classifier,
        styles: StyleModel,
        gallery: dict[int, np.ndarray],
    ) -> Moment:
        """Take in one image. time_ms must increase. Models and gallery may change at any time."""
        if self.recognizer is None or self.recognizer.model is not activity:
            self.recognizer = LiveRecognizer(activity, styles)
        height, width = image.shape[:2]
        seconds, aspect = time_ms / 1000, width / height

        frame = self.detector.detect(image, time_ms)
        state = self.recognizer.add(frame, seconds, aspect)
        self.identity.follow(frame, seconds, aspect)
        self.identity.look(image, frame, seconds, self.faces, gallery)
        who = self.identity.current(gallery)
        person = None if who == STRANGER else who

        verdict = None
        changes = []
        if person is not None and state.activity is not None:
            verdict = self.recognizer.verdict(str(person))
            now = self.recognizer.traits()
            if verdict and verdict.kind == COPYING and now:
                changes = _changes(now, styles.traits[state.activity], str(person), verdict.target)
        return Moment(frame, state, person, who == STRANGER, verdict, changes)


def _changes(now: Traits, usual: dict[str, Traits], person: str, target: str) -> list[Change]:
    own = usual[person]
    return [
        Change(name, getattr(now, name), getattr(own, name))
        for name in differences(now, own, usual[target])
    ]
