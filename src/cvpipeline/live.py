"""Turn a live stream of landmarks into a steady answer."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .classifier import UNSURE, Classifier, Prediction
from .extract import Frame
from .features import WINDOW, Track, latest
from .mimic import COPYING, NO_BASELINE, UNCLEAR, Verdict, judge
from .style import StyleModel, Traits, describe

INTERVAL = 0.25  # seconds between predictions
VOTES = 5  # predictions considered, so about a second of agreement
START_VOTES = 4  # needed to announce an activity
KEEP_VOTES = 2  # needed to keep announcing it
STYLE_VOTES = 12  # style needs longer to show: about 3 seconds
STYLE_NEEDED = 6
COPY_NEEDED = 8  # of STYLE_VOTES; calling someone a copycat needs more agreement
COPY_KEEP = 4  # needed to keep saying it

NOBODY = "nobody"
WARMING_UP = "warming_up"
NOTHING = "nothing"
ACTIVITY = "activity"


@dataclass
class LiveState:
    status: str  # NOBODY, WARMING_UP, NOTHING, UNSURE or ACTIVITY
    activity: str | None = None
    prediction: Prediction | None = None
    style: str | None = None  # whose way of moving this is, or UNSURE; None if not judged yet
    style_scores: dict[str, float] | None = None


class LiveRecognizer:
    """Feed it landmarks as they arrive. It only speaks up when recent predictions agree."""

    def __init__(self, model: Classifier, styles: StyleModel | None = None):
        self.model = model
        self.styles = styles
        self.style_votes: deque[Prediction] = deque(maxlen=STYLE_VOTES)
        self.recent: deque[np.ndarray] = deque(maxlen=STYLE_VOTES)  # the movement behind them
        self.copying: tuple[str, str] | None = None  # person and target last announced
        self.frames: deque[tuple[float, Frame]] = deque()
        self.votes: deque[str] = deque(maxlen=VOTES)
        self.features: np.ndarray | None = None  # the latest window, if it was clear
        self.next_at = 0.0
        self.state = LiveState(WARMING_UP)

    def add(self, frame: Frame, seconds: float, aspect: float) -> LiveState:
        self.frames.append((seconds, frame))
        while seconds - self.frames[0][0] > WINDOW:
            self.frames.popleft()
        if seconds >= self.next_at:
            self.next_at = seconds + INTERVAL
            before = self.state.activity
            self.state = self._decide(aspect)
            if self.state.activity != before:
                self.style_votes.clear()
                self.recent.clear()
                self.copying = None
            self._judge_style()
        return self.state

    def _decide(self, aspect: float) -> LiveState:
        self.features = None
        times = np.array([time for time, _ in self.frames])
        pose = np.array([frame.pose for _, frame in self.frames])
        if np.isnan(pose[:, 0, 0]).mean() > 0.5:
            self.votes.clear()
            return LiveState(NOBODY)
        if times[-1] - times[0] < WINDOW * 0.85:
            return LiveState(WARMING_UP)

        hands = np.array([frame.hands for _, frame in self.frames])
        features = latest(Track(times, pose, hands, aspect))
        if features is None:
            self.votes.append(UNSURE)
            return self._announce(None)
        [prediction] = self.model.predict(features[None])
        self.votes.append(prediction.label)
        self.features = features
        return self._announce(prediction)

    def _announce(self, prediction: Prediction | None) -> LiveState:
        current = self.state.activity
        for name in set(self.votes) - self.model.background - {UNSURE}:
            if self.votes.count(name) >= START_VOTES:
                return LiveState(ACTIVITY, name, prediction)
        if current and self.votes.count(current) >= KEEP_VOTES:
            return LiveState(ACTIVITY, current, prediction)
        resting = sum(vote in self.model.background for vote in self.votes)
        status = NOTHING if resting > len(self.votes) / 2 else UNSURE
        return LiveState(status, None, prediction)

    def _judge_style(self) -> None:
        activity = self.state.activity
        if activity is None or self.styles is None or activity not in self.styles.classifiers:
            return
        # Between strokes the activity can lapse for a moment; don't judge those windows.
        if self.features is not None and self.votes[-1] == activity:
            [prediction] = self.styles.predict(activity, self.features[None])
            self.style_votes.append(prediction)
            self.recent.append(self.features)
            self.state.style_scores = prediction.scores
        if len(self.style_votes) >= STYLE_NEEDED:
            [(label, votes)] = Counter(p.label for p in self.style_votes).most_common(1)
            agreed = votes >= STYLE_NEEDED and votes > len(self.style_votes) / 2
            self.state.style = label if agreed else UNSURE

    def verdict(self, person: str) -> Verdict | None:
        """Is this person moving in their own way? None until there is enough to go on.

        The person comes from their face, so this may be asked before or after a style is clear.
        """
        if len(self.style_votes) < STYLE_NEEDED:
            return None
        counts = Counter(judge(prediction, person) for prediction in self.style_votes)
        if Verdict(NO_BASELINE) in counts:
            return Verdict(NO_BASELINE)
        copied = {v.target: n for v, n in counts.items() if v.kind == COPYING}
        target, votes = max(copied.items(), key=lambda item: item[1], default=(None, 0))
        needed = COPY_KEEP if self.copying == (person, target) else COPY_NEEDED
        if votes >= needed:
            self.copying = (person, target)
            return Verdict(COPYING, target)
        self.copying = None
        others = {v: n for v, n in counts.items() if v.kind != COPYING}
        verdict, votes = max(others.items(), key=lambda item: item[1], default=(None, 0))
        return verdict if votes > len(self.style_votes) / 2 else Verdict(UNCLEAR)

    def traits(self) -> Traits | None:
        """How the person is moving right now, in plain terms."""
        return describe(np.array(self.recent)) if self.recent else None
