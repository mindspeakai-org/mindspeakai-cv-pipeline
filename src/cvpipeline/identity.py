"""Keep track of who is in front of the camera, including when their face is hidden."""

from collections import Counter, deque

import numpy as np

from .extract import Frame
from .faces import FaceReader, identify
from .landmarks import NOSE, SHOULDERS

INTERVAL = 0.5  # seconds between looks at the face
VOTES = 5
KNOWN_VOTES = 2
STRANGER_VOTES = 3
FORGET_AFTER = 1.0  # seconds without a body before starting again
JUMP = 1.5  # shoulder widths moved between frames that mean this is someone else

STRANGER = "stranger"


class IdentityTracker:
    """Once a face is recognised, the name sticks to that body until it leaves the view."""

    def __init__(self):
        self.votes: deque[int | str] = deque(maxlen=VOTES)
        self.next_look = 0.0
        self._last_seen = 0.0
        self._centre: np.ndarray | None = None

    def follow(self, frame: Frame, seconds: float, aspect: float) -> None:
        """Call for every frame, so a change of person is noticed."""
        shoulders = frame.pose[list(SHOULDERS), :2] * [aspect, 1]
        if np.isnan(shoulders).any():
            if seconds - self._last_seen > FORGET_AFTER:
                self._forget()
            return
        centre = shoulders.mean(axis=0)
        width = max(float(np.linalg.norm(shoulders[0] - shoulders[1])), 0.05)
        if self._centre is not None and np.linalg.norm(centre - self._centre) > JUMP * width:
            self._forget()
        self._centre, self._last_seen = centre, seconds

    def look(
        self,
        bgr: np.ndarray,
        frame: Frame,
        seconds: float,
        reader: FaceReader,
        gallery: dict[int, np.ndarray],
    ) -> None:
        """Check the face on the tracked body, at most every INTERVAL."""
        if seconds < self.next_look or np.isnan(frame.pose[NOSE, 0]):
            return
        self.next_look = seconds + INTERVAL
        height, width = bgr.shape[:2]
        nose = frame.pose[NOSE, :2] * [width, height]
        for face in reader.find(bgr):
            if face.contains(nose):
                person = identify(reader.embed(bgr, face), gallery)
                self.votes.append(STRANGER if person is None else person)
                return

    def current(self, gallery: dict[int, np.ndarray]) -> int | str | None:
        """A person's id, STRANGER, or None if no clear face has been seen yet."""
        counts = Counter(v for v in self.votes if v == STRANGER or v in gallery)
        people = [(n, person) for person, n in counts.items() if person != STRANGER]
        best, person = max(people, default=(0, None))
        strangers = counts[STRANGER]
        if best >= KNOWN_VOTES and best >= strangers:
            return person
        return STRANGER if strangers >= STRANGER_VOTES else None

    def _forget(self) -> None:
        self.votes.clear()
        self.next_look = 0.0
        self._centre = None
