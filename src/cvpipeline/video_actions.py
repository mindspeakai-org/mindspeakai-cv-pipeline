"""What someone looks to be doing, from a few seconds of small pictures round their upper body.

The model is Google's MoViNet-A0-Stream (Apache 2.0), trained on Kinetics-600: 600 kinds of short
web video. It is shown one picture at a time and keeps its own notes in between, so watching
someone costs one short run for each picture and never a whole clip again. OpenCV runs it, on the
processor.

Kinetics has "tasting beer" and "sipping cup" but no drinking, and in a living room its likeliest
class is often absurd. So a small layer of our own (`Head`) turns its 600 answers into the few
kinds of activity it was taught with labelled clips (`evaluation/action_learning.py`). What a home
teaches it besides is another such layer, of that home's own (`custom`). For anything else there is
no answer: reading, phones and brushing teeth were tried or couldn't be, and aren't claimed.

`picture` cuts out what it is shown: a square round one person's shoulders, sized by their body, in
which anybody else is painted over. Where two people can't be told apart there is no picture.

`VideoReader` does the watching, in a thread of its own, so that following people never waits for
it. What waits is bounded: when the computer can't keep up, the oldest pictures are left out, and
the answers say when what they saw was. Pictures are held in memory for seconds and never stored.
If the model can't be loaded, `problem` says why, and everything else goes on without it.

`watch` shows it a recorded clip the same way, for teaching from clips what is recognised live.
"""

import json
import logging
import time
from collections import deque
from collections.abc import Hashable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Thread

import cv2
import numpy as np

from .landmarks import ClipLandmarks
from .models import ensure_model
from .movement import SHOULDER, recorded

log = logging.getLogger(__name__)

DATA = Path(__file__).parent / "data"
HEAD = DATA / "video_head.json"
MODEL = "movinet_a0"
SIZE = 172  # pixels a side
EVERY = 0.2  # seconds from picture to picture: it learned from five a second
FRAMES = 16  # an answer is about at most this many of the latest: 3.2 seconds
LEAST = 5  # and isn't given before it has seen this many
LEAD = 3  # pictures from before a hand came up, to begin with
# Seconds one look at somebody lasts before the model begins anew with them, with their latest LEAD
# pictures. Each of its sixteen averages is over the latest FRAMES pictures of what the one before
# it made of them, so its answers go on changing for far longer than that after it began: watching
# the same pouring for 12 seconds was taken for something else five times as often as watching it
# anew every 6.4. And nothing was ever learned from a longer look than a clip of a few seconds.
LONGEST = 6.4
WAITING = 12  # pictures that may wait, of everyone together: any more, and answers come too late
OTHER = "other"  # the head's answer for none of the kinds it knows

# In body scales: the square's side, and how far its middle is above the shoulders
CROP, ABOVE = 4.5, 0.1
LEAST_CROP = 80  # pixels: smaller than this there is nothing to see
SHARED = 0.5  # of the person's part of the square inside somebody else's box: whose is it?
GREY = 114

# The model's notes: for each of its eleven convolutions over time how many pictures back it looks,
# and the shape of what it keeps; then how many numbers each of its averages over time has.
_BACK = (2, 2, 2, 4, 2, 2, 4, 2, 2, 2, 4)
_KEPT = (
    *[(80, 22, 22)] * 3, (184, 11, 11), (112, 11, 11), *[(184, 11, 11)] * 5, (384, 6, 6),
)  # fmt: skip
_AVERAGED = (24, 80, 80, 80, 184, 112, 184, 184, 184, 184, 184, 384, 280, 280, 344, 480)
_IN, _OUT = "serving_default_args_{}", "serving_default_output_{}_output"


@dataclass(frozen=True)
class Head:
    """Ours: from the model's 600 answers to the kinds of activity it was taught."""

    kinds: tuple[str, ...]  # OTHER several times: once for each unclaimed class it was taught
    weights: np.ndarray  # (kinds, 600)
    bias: np.ndarray

    def scores(self, logits: np.ndarray) -> dict[str, float]:
        """How much it looks like each kind; they sum to 1. Not a chance of being right."""
        return self.of(squash(logits))

    def of(self, squashed: np.ndarray) -> dict[str, float]:
        found = dict.fromkeys(self.kinds, 0.0)
        shares = _softmax(self.weights @ squashed + self.bias)
        for kind, score in zip(self.kinds, shares, strict=True):
            found[kind] += float(score)
        return found

    def to_dict(self) -> dict:
        return {
            "model": MODEL,
            "kinds": list(self.kinds),
            "weights": [[float(f"{v:.4g}") for v in row] for row in self.weights],
            "bias": [float(f"{v:.5g}") for v in self.bias],
        }

    @classmethod
    def from_dict(cls, found: dict) -> "Head":
        weights = np.asarray(found["weights"], float)
        if found["model"] != MODEL or weights.shape != (len(found["kinds"]), 600):
            raise ValueError("The head was trained for another video model")
        return cls(tuple(found["kinds"]), weights, np.asarray(found["bias"], float))

    @classmethod
    def load(cls, path: Path = HEAD) -> "Head":
        return cls.from_dict(json.loads(Path(path).read_text()))


def squash(logits: np.ndarray) -> np.ndarray:
    """The model's answers as the head takes them: log-probabilities, floored, around 0."""
    found = np.log(_softmax(np.asarray(logits, float)) + 1e-5)
    return found - found.mean(axis=-1, keepdims=True)


def _softmax(values: np.ndarray) -> np.ndarray:
    raised = np.exp(values - values.max(axis=-1, keepdims=True))
    return raised / raised.sum(axis=-1, keepdims=True)


class Stream:
    """One person's pictures so far, as the model keeps them."""

    def __init__(self):
        self.kept = [
            deque([np.zeros((1, *shape), np.float32)] * back, maxlen=back)
            for back, shape in zip(_BACK, _KEPT, strict=True)
        ]
        self.averaged: deque = deque(maxlen=FRAMES)  # of each of the latest pictures
        self.times: deque = deque(maxlen=FRAMES)


class VideoModel:
    """MoViNet-A0-Stream and our head. Not safe to share between threads."""

    def __init__(self, head: Head | None = None):
        self._net = cv2.dnn.readNetFromONNX(str(ensure_model(MODEL)))
        self.head = head or Head.load()
        self.labels = (DATA / "kinetics_600.txt").read_text().splitlines()
        self._outputs = [_OUT.format(i) for i in range(1 + len(_BACK) + len(_AVERAGED))]

    def step(self, stream: Stream, picture: np.ndarray) -> np.ndarray:
        """Show it the next `picture` of someone. Returns its 600 answers, about the latest FRAMES
        of them."""
        if len(stream.averaged) == FRAMES:
            stream.averaged.popleft()
        seen = len(stream.averaged) + 1
        net = self._net
        net.setInput(cv2.dnn.blobFromImage(picture, 1 / 255, swapRB=True), _IN.format(0))
        kept = [value for values in stream.kept for value in values]
        sums = [
            np.sum([one[i] for one in stream.averaged], axis=0, dtype=np.float32)
            if stream.averaged
            else np.zeros((1, size, 1, 1), np.float32)
            for i, size in enumerate(_AVERAGED)
        ]
        ones = np.ones((1, 1, 1, 1), np.float32)
        for at, value in enumerate([*kept, *sums, ones / seen, ones], 1):
            net.setInput(value, _IN.format(at))
        answers, *rest = net.forward(self._outputs)
        for values, now in zip(stream.kept, rest, strict=False):
            values.append(now.copy())
        stream.averaged.append([value.copy() for value in rest[len(_BACK) :]])
        return answers.reshape(-1).copy()


@dataclass(frozen=True)
class Answer:
    """What someone looked to be doing between two moments."""

    began: float  # when the first picture it is about was taken, on the caller's clock
    at: float  # and the last
    frames: int
    scores: dict[str, float]  # by kind of activity, with OTHER; they sum to 1
    top: tuple[tuple[str, float], ...]  # the model's own likeliest classes
    # All 600 of its answers, as a head takes them (`squash`): for what was taught at home
    seen: np.ndarray | None = field(default=None, compare=False)


def picture(
    bgr: np.ndarray, neck: np.ndarray, scale: float, own: tuple, others: list[tuple] = ()
) -> np.ndarray | None:
    """The square round someone's upper body, SIZE pixels a side, or None if it wouldn't show them
    alone. `neck` is the middle of their shoulders, `own` their box and `others` everyone else's.

    Whatever of another person isn't inside their own box is painted over, so that nobody is told to
    do what the one beside them does.
    """
    height, width = bgr.shape[:2]
    side = int(min(CROP * scale, height, width))
    if side < LEAST_CROP:
        return None
    left = int(np.clip(neck[0] - side / 2, 0, width - side))
    top = int(np.clip(neck[1] - ABOVE * scale - side / 2, 0, height - side))
    square = bgr[top : top + side, left : left + side]
    mine = _inside(own, left, top, side)
    shared = [box for other in others if (box := _inside(other, left, top, side)) is not None]
    if shared:
        if mine is None:
            return None
        x1, y1, x2, y2 = mine
        covered = np.zeros((side, side), bool)
        for a1, b1, a2, b2 in shared:
            covered[b1:b2, a1:a2] = True
        if covered[y1:y2, x1:x2].mean() > SHARED:
            return None
        covered[y1:y2, x1:x2] = False
        square = square.copy()
        square[covered] = GREY
    how = cv2.INTER_AREA if side >= SIZE else cv2.INTER_LINEAR
    return cv2.resize(square, (SIZE, SIZE), interpolation=how)


def _inside(box: tuple, left: int, top: int, side: int) -> tuple | None:
    """A box in a square's own pixels, cut to it, or None if it is outside."""
    x1, y1 = max(0, int(box[0]) - left), max(0, int(box[1]) - top)
    x2, y2 = min(side, int(box[2]) - left), min(side, int(box[3]) - top)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


@dataclass
class _Watched:
    stream: Stream = field(default_factory=Stream)
    answer: Answer | None = None


class VideoReader:
    """Watches people with one model, which is loaded when it is first shown somebody.

    `show` hands over a picture and returns at once; `answer` gives the latest answer about someone.
    Both may be called while it works. With `background` off it works during `show` instead, so that
    the same pictures always give the same answers: for tests, and for measuring.
    """

    def __init__(self, create=VideoModel, background: bool = True):
        self._create = create
        self._background = background
        self._model: VideoModel | None = None
        self.problem: str | None = None  # why it can't watch
        self.took = 0.0  # milliseconds for a picture, lately
        self.left_out = 0  # pictures never looked at, for want of time
        self.shown = 0
        self._people: dict[Hashable, _Watched] = {}
        self._waiting: deque = deque()
        self._changed = Condition()
        self._thread: Thread | None = None
        self._closed = False

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def waiting(self) -> int:
        return len(self._waiting)

    def show(self, who: Hashable, at: float, image: np.ndarray) -> None:
        """The next picture of someone. Whoever wasn't being watched begins to be."""
        if self.problem is not None or self._closed:
            return
        with self._changed:
            self._people.setdefault(who, _Watched())
            if len(self._waiting) >= WAITING:
                self._waiting.popleft()
                self.left_out += 1
            self._waiting.append((who, at, image))
            if self._background:
                if self._thread is None:
                    self._thread = Thread(target=self._work, name="video-actions", daemon=True)
                    self._thread.start()
                self._changed.notify()
                return
        self._next()

    def answer(self, who: Hashable) -> Answer | None:
        with self._changed:
            watched = self._people.get(who)
            return watched.answer if watched is not None else None

    def forget(self, who: Hashable) -> None:
        """Stop watching someone, or begin again with them: what was seen of them is dropped, and
        what waits is left out. The model makes one thing of all it was shown, in which something
        that has only just begun would be lost."""
        with self._changed:
            self._people.pop(who, None)
            self._waiting = deque(entry for entry in self._waiting if entry[0] != who)

    def reset(self) -> None:
        """Atomically drop all watched people and pending queued frames (e.g. on a scene cut)
        so delayed async predictions from the previous scene cannot land after the reset."""
        with self._changed:
            self._people.clear()
            self._waiting.clear()

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._people.clear()
            self._waiting.clear()
            self._changed.notify()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _work(self) -> None:
        while True:
            with self._changed:
                while not self._waiting and not self._closed:
                    self._changed.wait()
                if self._closed:
                    return
            self._next()

    def _next(self) -> None:
        """Look at the picture that has waited longest."""
        with self._changed:
            if not self._waiting:
                return
            who, at, image = self._waiting.popleft()
            watched = self._people.get(who)
        if watched is None or self.problem is not None:
            return
        try:
            if self._model is None:
                self._model = self._create()
            began = time.perf_counter()
            stream = watched.stream
            stream.times.append(at)
            logits = self._model.step(stream, image)
            if not np.isfinite(logits).all():
                raise ValueError("The video model gave no numbers")
            answer = None
            if len(stream.times) >= LEAST:
                answer = Answer(
                    stream.times[0], at, len(stream.times), self._model.head.scores(logits),
                    _likeliest(logits, self._model.labels), squash(logits),
                )  # fmt: skip
            took = 1000 * (time.perf_counter() - began)
        except Exception as error:  # a missing file or library: actions do without it
            log.exception("The video model failed; going on without it")
            with self._changed:
                self.problem = str(error) or type(error).__name__
                self._people.clear()
                self._waiting.clear()
            return
        with self._changed:
            self.took = took if not self.shown else 0.9 * self.took + 0.1 * took
            self.shown += 1
            if self._people.get(who) is watched:  # else they were forgotten meanwhile
                watched.answer = answer


def watch(
    video: Path, clip: ClipLandmarks, model: VideoModel, part: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Show the model a recorded clip, or only the `part` of it between two moments in seconds, as
    it is shown somebody in front of a camera: a picture of them every EVERY seconds, cut out by
    their body points, in looks of LONGEST seconds that each begin with the LEAD pictures before.
    Returns its 600 answers and when each was given: those it would give live, so none about
    fewer than LEAST pictures."""
    since, until = part or (0.0, np.inf)
    body = [found for found in recorded(clip) if since <= found[0] <= until]
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30
        times, answers, scales = [], [], []
        stream, began, looked, lately = Stream(), since, 0, deque(maxlen=LEAD)
        due, at, index = since, 0, -1
        while capture.grab():
            index += 1
            clock = index / fps
            if clock > until:
                break
            while at < len(body) and body[at][0] <= clock + 1e-6:
                scales.append(body[at][2])
                at += 1
            if clock + 1e-6 < due or not at or clock - body[at - 1][0] > EVERY:
                continue
            ok, image = capture.retrieve()
            if not ok:
                break
            due = max(due + EVERY, clock)
            neck = body[at - 1][1][[*SHOULDER.values()], :2].mean(axis=0)
            height, width = image.shape[:2]
            shown = picture(image, neck, float(np.median(scales[-50:])), (0, 0, width, height))
            if shown is None:
                continue
            lately.append(shown)
            if looked and clock - began >= LONGEST:
                stream, began, looked = Stream(), clock, 0
                for earlier in [*lately][:-1]:
                    model.step(stream, earlier)
                    looked += 1
            elif not looked:
                began = clock
            answer = model.step(stream, shown)
            looked += 1
            if looked >= LEAST:
                answers.append(answer)
                times.append(clock)
    finally:
        capture.release()
    return np.array(times), np.array(answers, np.float32).reshape(-1, 600)


def _likeliest(logits: np.ndarray, labels: list[str], count: int = 3) -> tuple:
    chances = _softmax(np.asarray(logits, float))
    best = np.argsort(-chances)[:count]
    return tuple((labels[i], round(float(chances[i]), 3)) for i in best)
