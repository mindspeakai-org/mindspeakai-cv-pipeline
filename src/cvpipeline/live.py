"""Turn a live stream of landmarks into a steady answer."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .activity import UNSURE, ActivityModel, Prediction
from .extract import Frame
from .features import WINDOW, Track, latest

INTERVAL = 0.25  # seconds between predictions
VOTES = 5  # predictions considered, so about a second of agreement
START_VOTES = 4  # needed to announce an activity
KEEP_VOTES = 2  # needed to keep announcing it

NOBODY = "nobody"
WARMING_UP = "warming_up"
NOTHING = "nothing"
ACTIVITY = "activity"


@dataclass
class LiveState:
    status: str  # NOBODY, WARMING_UP, NOTHING, UNSURE or ACTIVITY
    activity: str | None = None
    prediction: Prediction | None = None


class LiveRecognizer:
    """Feed it landmarks as they arrive. It only speaks up when recent predictions agree."""

    def __init__(self, model: ActivityModel):
        self.model = model
        self.frames: deque[tuple[float, Frame]] = deque()
        self.votes: deque[str] = deque(maxlen=VOTES)
        self.next_at = 0.0
        self.state = LiveState(WARMING_UP)

    def add(self, frame: Frame, seconds: float, aspect: float) -> LiveState:
        self.frames.append((seconds, frame))
        while seconds - self.frames[0][0] > WINDOW:
            self.frames.popleft()
        if seconds >= self.next_at:
            self.next_at = seconds + INTERVAL
            self.state = self._decide(aspect)
        return self.state

    def _decide(self, aspect: float) -> LiveState:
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
