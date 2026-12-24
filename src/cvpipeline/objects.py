"""Following things: which bottle is which, whether it rests or moves, and when it was last seen.

`Items` takes the detector's boxes of the things in `kinds`, frame by frame, and gives each one a
number that means something only within one monitoring session: Bottle #01, Cup #02.

Things aren't followed as people are (`tracking`). They mostly stay where they are, for hours;
they are small, so between two frames a carried one can jump by more than its own size; and a
hand round one hides half of it. So:

- a box may be matched by where it is, not only by how much it overlaps, and by its size, kind
  and colours together;
- a weak box (scene.WEAK_OBJECT) can continue something already followed. By itself it is only a
  candidate, and stays one however often it is seen: what looks a little like a phone does so in
  every frame, so seeing it again proves nothing. A closer look (`closer`) sees it anew. What it is
  believed on is the average of both: on labelled photos that kept 72% of what was there, where
  the whole picture alone kept 62% at the same three in four being right (OBJECT_RECOGNITION.md);
- small things half hidden by a hand are often taken for one another (a cup raised to the mouth
  is detected as a phone), so a box of another such kind in the same place continues a track. It
  keeps its kind until the evidence of the last quarter of a minute is clearly for another, and
  evidence from when it is at a face, where a hand hides it, isn't counted. Called again what it
  was called before, it has the number it had then;
- one thing is in one place: boxes that all but coincide are of the same thing whatever they are
  called, and what is shown already is asked first which sighting is of it. Otherwise a candidate
  beside a phone, or a notebook that isn't seen just now, takes what was seen of another thing
  whenever that fits a little better, and one thing is shown as two.

Only a real detection counts as having seen something. When the scheduler skips the detector, or
it finds nothing, `observed` is False, `last_seen` stays where it was, and the box is where the
thing is thought to be: where it last was or, if it is being held, beside the hand.

After it has not been seen for a while a thing is no longer visible and is forgotten, with one
exception: the same kind of thing found again in the very same place, with no other it could be,
gets its number back. Anywhere else it is a new one, because nothing shows that it is the same.

Positions kept over time are where they would be had the camera never moved: `place`.
"""

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import appearance
from .kinds import KINDS, PORTABLE, TRACKED, alike, close
from .scene import Detection, overlap, part_of

TENTATIVE = "tentative"  # not yet seen often enough to be shown
VISIBLE = "visible"  # seen, for too short a time to say whether it rests
STATIONARY, MOVING = "stationary", "moving"
LOST = "temporarily_lost"
GONE = "no_longer_visible"

START = 0.4  # confidence from which a box may be of anything it is called (each kind: `start`)
# And from which it may be worth a closer look. Of those under it 4 in 100 were right on photos
CANDIDATE = 0.25
CONFIRM_HITS, CONFIRM_SECONDS = 3, 0.25  # seen this often, over this long, to be shown
TENTATIVE_MISSES = 2
SAME_CANDIDATE = 0.4  # IoU with something not yet shown, for a second box to be of that
STAYS = 0.75  # of what a kind has to start with, for a sighting to count towards being shown
# Something new waits up to this long to be looked at closer, unless it is surer than SURE. If
# nobody looks by then, the whole picture has to do
WAIT_FOR_LOOK, SURE = 3.0, 0.75
LATELY = 10  # sightings over which it is averaged how sure the whole picture is of something
# Two views that agree needn't be quite as sure as one: on photos an average of 0.45 was right as
# often as 0.5 from the whole picture alone, and found more
AGREEING = 0.05
# A closer look speaks of the picture it was made of. One in vain says nothing any more once the
# whole picture has become this much surer than it was then: it was blurred, or half hidden
OUTDATED = 0.2
OVERSIZE = 0.2  # more is asked of something that fills more of the picture than its kind does
# What it is called: the evidence is confidence squared, by name, so that being sure once counts for
# more than being unsure twice. It is one sighting's worth at most every EVIDENCE_EVERY seconds, and
# no more than ENOUGH of it is remembered, so that newer can outweigh it. That is a quarter of a
# minute of sure sightings: a thing doesn't become another, and a mouse seen from the side is
# called a phone for many seconds on end. A wrong name from its first seconds is put right in as
# many. Of what isn't shown yet only the last second or two count (ENOUGH_NEW): it has no name to
# keep, and is to be shown as soon as it is clear what it is
EVIDENCE_EVERY, ENOUGH, ENOUGH_NEW = 0.2, 50.0, 2.5
CONFLICT = 0.75  # the second name's share of the first's from which it can't be told which
# For it to be called something else: that name's share of the evidence for the two, if they are of
# the same group, or of different ones, and the least there has to be for it
RENAME, RENAME_FAR, RENAME_LEAST = 0.6, 0.75, 0.7
OTHER_COLOURS = 0.5  # less alike than this, it isn't the same thing under another name
SAME_BOX = 0.6  # IoU from which boxes are of one thing, called by several names
WITHIN = 0.85  # share of a box inside another of its kind that makes it a part of that one
REACH, REACH_A_SECOND = 0.6, 1.2  # how far a thing may be from where it was, in its own sizes
# What it costs to take a thing as not seen: as much as the least likely sighting of it. Without
# it every thing would be given some box if there is one to give, and a thing not seen in a frame
# would take another's, which then takes a worse one
UNSEEN = 1.0
REACH_WEAK = 0.4  # and for a box too weak to begin a track, which may be of anything
CLEAR = 0.33  # detection confidence, lately, from which its movement says something
# The smaller diagonal as a share of the larger, and for a box of another kind
LEAST_ALIKE_SIZE, LEAST_LOOKALIKE_SIZE = 0.4, 0.6
LOST_AFTER = 0.7  # seconds; the scheduler may skip the detector for up to 0.45
# Seconds unseen before it is no longer visible; longer behind a person, or in a hand
KEEP, KEEP_HIDDEN = 5.0, 15.0
HIDDEN = 0.5  # share of its box that people's boxes cover for it to be hidden behind them
IN_HAND = 1.5  # of its sizes from where the hand that has it would have it
RETURN_SECONDS, RETURN_NEAR = 120.0, 0.4  # found again in the same place, in its own sizes
DULL_SECONDS = 20.0  # a candidate back where one was looked at in vain isn't new to look at
STILL_SECONDS, STILL = 0.5, 0.12  # resting: within this many of its sizes for this long
MOVED = 0.3  # of its sizes from where it rested
ELSEWHERE = 1.0  # of its sizes from where it rested, to be told as having been moved
TRAIL_SECONDS = 5.0
PLACE_SIZE = (12, 12)  # the picture of the place where it rests
# How far, in CIELAB, the middle of that picture is from what it was once the thing has gone. It
# is about 2 while a bottle stands there, and 25 for a dark one taken from in front of the dark
PLACE_CHANGED = 12


@dataclass(frozen=True)
class Sighting:
    """One thing the detector found in one frame, under every name it gave it."""

    box: tuple
    scores: dict[str, float]  # the best, by name, wherever it was seen
    whole: dict[str, float] = field(default_factory=dict)  # in the whole picture
    closer: dict[str, float] = field(default_factory=dict)  # in a closer look

    @property
    def score(self) -> float:
        return max(self.scores.values())

    @property
    def best(self) -> str:
        return max(self.scores, key=self.scores.get)


@dataclass(frozen=True)
class Candidate:
    """What was made of one sighting: for whoever wants to know why something isn't shown."""

    sighting: Sighting
    item: "Item | None"  # what it was taken for
    reason: str


@dataclass(eq=False)
class Rest:
    """Where a thing came to rest, as a place, and what that spot looks like with it there."""

    place: np.ndarray  # its centre
    size: float
    since: float
    until: float  # last seen there
    shape: float  # height over width
    picture: np.ndarray | None = None
    covered: float = 0.0  # the share of it inside people's boxes when that was taken


@dataclass(eq=False)
class Item:
    category: str
    box: tuple  # in the frame: where it was just seen, or is thought to be
    first_seen: float
    last_seen: float  # when it was last really detected
    confidence: float  # of that detection
    number: int = 0  # 0 until confirmed
    state: str = TENTATIVE
    observed: bool = True  # detected in the latest frame
    hits: int = 1
    misses: int = 0
    names: Counter = field(default_factory=Counter)  # the evidence lately, by kind
    weighed: float = -np.inf  # when that was last added to
    track: int = 0  # as `number`, but across all kinds, and it stays if it is called another
    numbers: dict[str, int] = field(default_factory=dict)  # those it had, by what it was called
    strong_since: float | None = None  # since when it was seen well enough to be shown
    faint: int = 0  # sightings since then that weren't
    whole: float = 0.0  # how sure the whole picture has been of it lately, on average
    wholes: int = 0  # and how often it was seen there
    look: float | None = None  # how sure closer looks at it were, on average; 0: not seen there
    looks: int = 0
    looked: float = -np.inf  # when the last one was
    look_whole: float = 0.0  # how sure the whole picture was of it then
    after: float = 0.0  # and over the last few sightings since
    afters: int = 0
    larger: tuple | None = None  # what a closer look found it to be only a part of
    no_look: bool = False  # it fills so much of the picture that a closer look shows no more
    sources: set[str] = field(default_factory=set)  # "whole" and "closer": where it was seen
    at_face: bool = False  # a hand is hiding part of it there, so what it is called means little
    face_since: float = np.inf  # when it came there
    reason: str = ""  # why it is shown, or isn't
    trail: deque = field(default_factory=deque)  # (seconds, x, y) places, when seen
    colours: np.ndarray | None = None
    rest: Rest | None = None  # where it rests, or rested before it moved
    guided: bool = False  # its box follows a hand while it isn't seen
    clarity: float = 0.0  # detection confidence lately
    announced: bool = False  # it was told that it is no longer visible
    moved_from: float | None = None  # it came to rest elsewhere than it rested until then

    @property
    def id(self) -> str:
        return f"{self.category}_{self.number:02d}"

    @property
    def portable(self) -> bool:
        return self.category in PORTABLE

    @property
    def stability(self) -> float:
        """The share of the latest evidence that is for what it is called."""
        return self.names[self.category] / max(sum(self.names.values()), 1e-9)

    @property
    def uncertainty(self) -> float:
        """Normalised Shannon entropy of the tracked class evidence in [0, 1]."""
        total = float(sum(self.names.values()))
        n = len(self.names)
        if total <= 1e-9 or n <= 1:
            return 0.0 if total > 1e-9 else 1.0
        probs = np.clip(np.asarray(list(self.names.values()), dtype=np.float64) / total, 1e-12, 1.0)
        return float(-np.sum(probs * np.log(probs)) / np.log(n))

    def alternatives(self, top_k: int = 5) -> list[list]:
        """Top-k [label, share] pairs from the temporal class distribution."""
        total = float(sum(self.names.values()))
        if total <= 1e-9:
            return []
        return [
            [name, round(float(val) / total, 4)]
            for name, val in self.names.most_common(top_k)
        ]

    @property
    def strength(self) -> float:
        """How sure the whole picture has been of it on average, and a closer look if there was."""
        if self.look is None:
            return self.whole
        return (self.whole + self.look) / 2 if self.wholes else self.look

    @property
    def size(self) -> float:
        return _size(self.box)

    @property
    def centre(self) -> np.ndarray:
        return _centre(self.box)

    def trust(self, clock: float) -> float:
        """How well it is being followed, from 0 to 1: how confident its detections have been,
        less for every second without one. A guide, not a probability."""
        return self.clarity * max(0.0, 1 - max(0.0, clock - self.last_seen) / KEEP)

    @property
    def clear(self) -> bool:
        """Detected well enough lately to go by how it moves: weak boxes jump about."""
        return self.clarity >= CLEAR

    def expect(self, centre: np.ndarray) -> None:
        """While it isn't seen: it is in a hand, so it is where the hand takes it."""
        if not self.observed:
            half = np.array([self.box[2] - self.box[0], self.box[3] - self.box[1]]) / 2
            self.box = (*(centre - half), *(centre + half))
            self.guided = True


def sightings(found: list[Detection], closer: Iterable[Detection] = ()) -> list[Sighting]:
    """The things found in one frame, each once, however many names or part boxes it was given
    and whether it was found in the whole picture, in a closer look or in both."""
    merged: list[Sighting] = []
    seen = [(d, False) for d in found] + [(d, True) for d in closer]
    for detection, near in sorted(seen, key=lambda pair: -pair[0].confidence):
        category = TRACKED.get(detection.label)
        if category is None:
            continue
        for other in merged:
            shared = overlap(detection.bbox, other.box)
            # Boxes in the same place are of one thing whatever they are called: an armchair is a
            # chair and a sofa. A box inside another is a part of it only if they look alike
            if shared >= SAME_BOX or (
                category in PORTABLE
                and any(alike(category, name) for name in other.scores)
                and part_of(detection.bbox, other.box) >= WITHIN
            ):
                # A part of it says little about what the whole is
                sure = detection.confidence * (1 if shared >= SAME_BOX else shared)
                for scores in (other.scores, other.closer if near else other.whole):
                    scores[category] = max(scores.get(category, 0.0), sure)
                break
        else:
            part = _only_part(category, detection, merged)
            if part is not None:  # its face was surer than the whole clock
                scores = merged[part].closer if near else merged[part].whole
                scores[category] = max(scores.get(category, 0.0), detection.confidence)
                merged[part] = replace(merged[part], box=detection.bbox)
                continue
            named = {category: detection.confidence}
            only = {"closer" if near else "whole": dict(named)}
            merged.append(Sighting(detection.bbox, named, **only))
    return merged


def _only_part(category: str, whole: Detection, merged: list[Sighting]) -> int | None:
    """Which of them something is the whole of. None if of several: then it is a box round them
    all. Nor is a weak box: round something small and unclear there are many, of any size."""
    if category not in PORTABLE or whole.confidence < START:
        return None
    box = whole.bbox
    inside = [
        i for i, m in enumerate(merged) if m.best == category and part_of(m.box, box) >= WITHIN
    ]
    alone = len(inside) == 1 and _size(merged[inside[0]].box) >= LEAST_ALIKE_SIZE * _size(box)
    return inside[0] if alone else None


class Items:
    """Every thing followed in one session. Not safe to share between threads."""

    def __init__(self):
        self.items: list[Item] = []
        self._numbers: Counter = Counter()
        self._gone: list[Item] = []  # lately, resting when last seen
        self._dull: list[Item] = []  # candidates that came to nothing though looked at closer
        self._camera = np.zeros(2)  # how far the picture had moved at the latest frame
        self._clock = 0.0
        self._tracks = 0
        self._diagonal = np.inf  # of the picture
        # Whether somebody looks closer at what is unsure. If so, new things wait for that
        self.looks_closer = False
        # Phase 9E.4: exponentially decayed probabilistic class tracking without hard at_face lock
        self.probabilistic = False
        self.candidates: list[Candidate] = []  # what became of all that was seen in this frame
        self.renamed: list[Item] = []  # called something else from this frame on

    def confirmed(self) -> list[Item]:
        return [item for item in self.items if item.number]

    def follows(self, thing: Detection) -> bool:
        """Whether a box is on something that is being followed already, and is nothing new."""
        category = TRACKED.get(thing.label)
        return category is not None and any(
            _on(category, thing.bbox, item) for item in self.confirmed()
        )

    def unsure(self) -> list[Item]:
        """What a closer look would help with, whatever has waited longest first: candidates seen
        more than once, and things whose name is in doubt."""
        found = [
            item
            for item in self.items
            if item.portable and item.observed and not item.at_face and not item.no_look
            and self._clock > item.first_seen
            and (item.stability < RENAME if item.number else item.strength < SURE)
        ]  # fmt: skip
        return sorted(found, key=lambda item: (item.looked, item.first_seen))

    def place(self, point) -> np.ndarray:
        """Where a point of the latest frame would be had the camera never moved."""
        return np.asarray(point, float) - self._camera

    def update(
        self,
        clock: float,
        found: list[Detection],
        image: np.ndarray | None = None,
        camera=(0.0, 0.0),
        people: list[tuple] = (),
        closer: Iterable[Detection] = (),
        looked: Iterable[tuple] = (),
    ) -> tuple[list[Item], list[Item]]:
        """Take in one frame the detector really looked at. Returns the things newly followed,
        and those that are no longer visible. `closer` is what closer looks found in it, and
        `looked` where in the picture they were."""
        self._begin(clock, camera)
        if image is not None:
            self._diagonal = float(np.hypot(*image.shape[:2]))
        self.candidates, self.renamed = [], []
        seen = sightings(found, closer)
        matched = self._match(seen, image)
        for item, sighting in matched:
            self._see(item, sighting, image, people)
        taken = {id(sighting) for _, sighting in matched}
        with_item = {id(item) for item, _ in matched}
        self._looked_at(matched, list(looked))
        gone = self._miss([i for i in self.items if id(i) not in with_item], people)
        for sighting in seen:
            if id(sighting) in taken:
                continue
            if self._part_of_a_laptop(sighting):
                self.candidates.append(Candidate(sighting, None, "Part of a laptop"))
            else:
                self._start(sighting, image)
        # The largest first, so that a part of something isn't shown before the whole
        waiting = sorted((i for i in self.items if not i.number), key=lambda i: -i.size)
        new = [item for item in waiting if self._confirm(item)]
        for item, sighting in matched:
            if item.number and item not in new:
                self._rename(item, image)
            self.candidates.append(Candidate(sighting, item, item.reason))
        for item in self.items:
            self._judge(item)
        return new, gone

    def skip(self, clock: float, camera=(0.0, 0.0)) -> None:
        """A frame the detector didn't look at: nothing was seen, and nothing was missed."""
        self.candidates, self.renamed = [], []
        self._begin(clock, camera)

    def interrupt(self) -> None:
        """Coverage stopped: whatever was moving, or in a hand, may be anywhere afterwards."""
        self.items = [i for i in self.items if i.number and i.rest is not None and not i.guided]
        for item in self.items:
            item.observed = False
            item.trail.clear()
            item.state = LOST

    def forget(self) -> None:
        """After a long gap nothing says that anything is still the same."""
        self.items, self._gone, self._dull = [], [], []

    def left_its_place(self, item: Item, image: np.ndarray, people: list[tuple] = ()) -> bool:
        """Whether the spot where something rested no longer looks as it did with it there.

        False while someone is in front of it who wasn't then; the caller knows of hands.
        """
        rest = item.rest
        if rest is None or rest.picture is None:
            return False
        spot = self._rest_box(rest)
        if _covered(spot, people) - rest.covered > 0.3:
            return False
        now = appearance.patch(image, _round_it(spot), PLACE_SIZE)
        if now is None:
            return False
        middle = np.abs(now - rest.picture).sum(axis=2)[2:10, 3:9]  # without what is round it
        return float(middle.mean()) >= PLACE_CHANGED

    def rest_box(self, item: Item) -> tuple | None:
        """Where it rested, as a box in the latest frame."""
        return None if item.rest is None else self._rest_box(item.rest)

    def _rest_box(self, rest: Rest) -> tuple:
        height = rest.size / np.hypot(1, 1 / rest.shape)
        half = np.array([height / rest.shape, height]) / 2
        centre = rest.place + self._camera
        return (*(centre - half), *(centre + half))

    def _begin(self, clock: float, camera) -> None:
        moved = np.asarray(camera, float) - self._camera
        self._camera, self._clock = np.array(camera, float), clock
        for item in self.items:
            item.observed = False
            if moved.any():
                x1, y1, x2, y2 = item.box
                item.box = (x1 + moved[0], y1 + moved[1], x2 + moved[0], y2 + moved[1])

    def _match(self, seen: list[Sighting], image) -> list[tuple[Item, Sighting]]:
        """Which thing each sighting is of. What is shown already takes its own first: a candidate
        beside it, or a second box on it, would otherwise take its place whenever that fits a
        little better, and be shown as a second one."""
        matched: list[tuple[Item, Sighting]] = []
        for shown in (True, False):
            taken = {id(sighting) for _, sighting in matched}
            left = [sighting for sighting in seen if id(sighting) not in taken]
            items = [item for item in self.items if bool(item.number) is shown]
            matched += self._assign(items, left, image)
        return matched

    def _assign(self, items: list[Item], seen: list[Sighting], image) -> list:
        if not items or not seen:
            return []
        never = 1e3
        costs = np.full((len(items), len(seen) + len(items)), UNSEEN)  # the last: not seen at all
        costs[:, : len(seen)] = never
        of_a_kind = Counter(item.category for item in self.items if item.colours is not None)
        for row, item in enumerate(items):
            for column, sighting in enumerate(seen):
                cost = self._cost(item, sighting)
                if cost is None:
                    continue
                # Colours cost time, and matter only where there is something to mix it up with
                if image is not None and item.colours is not None and of_a_kind[item.category] > 1:
                    now = appearance.colours(image, sighting.box)
                    if now is not None:
                        cost += 0.3 * (1 - float(np.sqrt(now * item.colours).sum()))
                costs[row, column] = cost
        rows, columns = linear_sum_assignment(costs)
        return [
            (items[r], seen[c])
            for r, c in zip(rows, columns, strict=True)
            if c < len(seen) and costs[r, c] < never
        ]

    def _cost(self, item: Item, sighting: Sighting) -> float | None:
        """How unlikely it is that this is that thing, or None if it can't be."""
        size, other = item.size, _size(sighting.box)
        ratio = min(size, other) / max(size, other)
        shared = overlap(item.box, sighting.box)
        distance = float(np.hypot(*(item.centre - _centre(sighting.box))))
        weak = sighting.score < START
        reach = REACH_WEAK if weak else REACH
        if item.portable and not weak:
            reach += REACH_A_SECOND * min(self._clock - item.last_seen, 1.0)
        if ratio < (LEAST_LOOKALIKE_SIZE if weak else LEAST_ALIKE_SIZE) or (
            distance > reach * size and shared < 0.3
        ):
            return None
        own = sighting.scores.get(item.category, 0.0)
        if own:
            name = 0.2 * (1 - own / sighting.score)
        elif not item.number:  # candidates are kept apart by name: the surest is shown first
            return None
        elif shared >= SAME_BOX:  # in its very place, under any name
            name = 0.35
        elif any(alike(item.category, name) for name in sighting.scores):
            if ratio < LEAST_LOOKALIKE_SIZE or (shared < 0.3 and distance > 0.4 * size):
                return None
            name = 0.35
        else:
            return None
        cost = 0.45 * min(distance / (reach * size), 1.0) + 0.25 * (1 - shared) + 0.15 * (1 - ratio)
        return cost + name

    def _see(self, item: Item, sighting: Sighting, image, people: list[tuple]) -> None:
        clock = self._clock
        item.box, item.observed, item.guided, item.misses = sighting.box, True, False, 0
        item.last_seen, item.confidence = clock, sighting.score
        item.clarity = 0.8 * item.clarity + 0.2 * sighting.score if item.number else sighting.score
        if self.probabilistic and image is not None and item.colours is not None:
            now_col = appearance.colours(image, item.box)
            if now_col is not None and float(np.sqrt(now_col * item.colours).sum()) < OTHER_COLOURS:
                # Sharp appearance shift in the same box -> decay ALL prior class evidence
                # uniformly so stale labels can't block or resurrect on a genuine replacement.
                for key in list(item.names):
                    item.names[key] *= 0.2
                item.colours = now_col
                self._tracks += 1
                item.track, item.first_seen, item.rest = self._tracks, self._clock, None
                item.numbers = {}
                item.reason = "Replaced by a different object"
        self._weigh(item, sighting)
        if not item.number:
            item.category = item.names.most_common(1)[0][0]
            self._count(item, sighting)
        else:
            item.hits += 1
        item.trail.append((clock, *self.place(item.centre)))
        while clock - item.trail[0][0] > TRAIL_SECONDS:
            item.trail.popleft()
        if image is not None and item.portable and item.colours is None:
            item.colours = appearance.colours(image, item.box)
        # The picture of its place, while it rests there and no hand is likely to be in it
        rest = item.rest
        if item.state == STATIONARY and rest is not None and image is not None:
            if rest.picture is None and sighting.scores.get(item.category, 0.0) >= START:
                spot = self._rest_box(rest)
                rest.picture = appearance.patch(image, _round_it(spot), PLACE_SIZE)
                rest.covered = _covered(spot, people)

    def _weigh(self, item: Item, sighting: Sighting) -> None:
        """Add to the evidence for what something is called."""
        item.sources |= {name for name in ("whole", "closer") if getattr(sighting, name)}
        if self.probabilistic:
            # Phase 9E.4: exponential decay lets strong new evidence overturn stale labels,
            # and lowers weight gently when occluded at the face instead of freezing permanently.
            dt = max(0.0, min(self._clock - item.weighed, 5.0)) if np.isfinite(item.weighed) else 0.0
            decay = float(np.exp(-dt / 1.5)) if dt > 0 else 1.0
            item.weighed = self._clock
            for key in list(item.names):
                item.names[key] *= decay
                if item.names[key] < 1e-4:
                    del item.names[key]
            quality = 0.35 if item.at_face else 1.0
            for name, score in sighting.scores.items():
                if score <= 0.0:
                    continue
                # Continuous log-likelihood proxy weighted by observation quality
                item.names[name] += quality * (score ** 2)
            return
        if item.at_face:
            return
        # Frames close in time show the same picture: they aren't so many opinions
        worth = min((self._clock - item.weighed) / EVIDENCE_EVERY, 1.0)
        item.weighed = self._clock
        for name, score in sighting.scores.items():
            # For what is shown, only a box that could have begun a thing of that name says what
            # it is. Weaker ones are as often of the wrong name as of the right one
            if item.number and score < _start(name):
                continue
            item.names[name] += worth * score**2
        total = sum(item.names.values())
        most = ENOUGH if item.number else ENOUGH_NEW
        if total > most:
            for name in item.names:
                item.names[name] *= most / total

    def _count(self, item: Item, sighting: Sighting) -> None:
        """Whether something not yet shown has been seen well enough, often enough."""
        if sighting.whole:
            item.wholes += 1
            now = sighting.whole.get(item.category, 0.0)
            item.whole += (now - item.whole) / min(item.wholes, LATELY)
            item.afters += 1
            item.after += (now - item.after) / min(item.afters, CONFIRM_HITS)
            if (
                item.look is not None and item.look < CANDIDATE and item.afters >= CONFIRM_HITS
                and item.after >= item.look_whole + OUTDATED
            ):  # fmt: skip
                item.look, item.looks, item.looked = None, 0, -np.inf  # so another is due
        start = _start(item.category)
        if item.strong_since is None:
            if sighting.score >= start:
                item.strong_since, item.hits, item.faint = self._clock, 1, 0
        elif sighting.score >= STAYS * start:
            item.hits, item.faint = item.hits + 1, 0
        else:
            item.faint += 1
            if item.faint > TENTATIVE_MISSES:
                item.strong_since, item.hits = None, 0

    def _looked_at(self, matched: list[tuple[Item, Sighting]], looked: list[tuple]) -> None:
        """What closer looks say of each thing that they found, or had all of in view."""
        for item, sighting in matched:
            now = sighting.closer.get(item.category, 0.0)
            if now or any(part_of(item.box, place) >= 0.98 for place in looked):
                item.look = now if item.look is None else 0.5 * (item.look + now)
                item.looks, item.looked = item.looks + 1, self._clock
                item.look_whole = sighting.whole.get(item.category, 0.0)
                item.after, item.afters = 0.0, 0

    def _miss(self, unseen: list[Item], people: list[tuple]) -> list[Item]:
        gone = []
        for item in unseen:
            item.misses += 1
            if not item.number:
                if item.misses > TENTATIVE_MISSES:
                    self.items.remove(item)
                    if item.looks:
                        self._dull.append(item)
                continue
            keep = KEEP
            if item.guided or _covered(item.box, people) >= HIDDEN:
                keep = KEEP_HIDDEN
            if self._clock - item.last_seen > keep:
                item.state = GONE
                self.items.remove(item)
                gone.append(item)
                if item.rest is not None and not item.guided:
                    self._gone.append(item)
        self._gone = [i for i in self._gone if self._clock - i.last_seen <= RETURN_SECONDS]
        self._dull = [i for i in self._dull if self._clock - i.last_seen <= DULL_SECONDS]
        return gone

    def _start(self, sighting: Sighting, image) -> None:
        category = sighting.best
        for item in self.items:  # a second box on something already followed is not a second thing
            # An unsure one mustn't hide what is only near it
            same = item.number or overlap(sighting.box, item.box) >= SAME_CANDIDATE
            if item.observed and same and _on(category, sighting.box, item):
                self.candidates.append(Candidate(sighting, None, f"On {_the(item)} already"))
                return
        least = CANDIDATE if KINDS[category].portable else _start(category)
        if sighting.score < least:
            reason = f"Too unsure: {sighting.score:.2f}, needs {least:.2f}"
            self.candidates.append(Candidate(sighting, None, reason))
            return
        item = Item(category, sighting.box, self._clock, self._clock, sighting.score, hits=0)
        item.clarity = sighting.score
        self._weigh(item, sighting)
        self._count(item, sighting)
        item.trail.append((self._clock, *self.place(item.centre)))
        for old in [i for i in self._dull if alike(i.category, category)]:
            if np.hypot(*(np.subtract(old.trail[-1][1:], item.trail[-1][1:]))) <= (
                RETURN_NEAR * item.size
            ):
                self._dull.remove(old)
                item.looks, item.looked = max(item.looks, old.looks), max(item.looked, old.looked)
        if sighting.closer:
            item.look, item.looks = sighting.closer.get(category, 0.0), item.looks + 1
            item.looked, item.look_whole = self._clock, sighting.whole.get(category, 0.0)
        if image is not None and item.portable:
            item.colours = appearance.colours(image, item.box)
        self.items.append(item)
        self.candidates.append(Candidate(sighting, item, "Seen for the first time"))

    def _part_of_a_laptop(self, sighting: Sighting) -> bool:
        """The lid and the keyboard of an open one are often called books."""
        return any(alike(name, "laptop") for name in sighting.scores) and any(
            part_of(sighting.box, item.box) >= WITHIN
            for item in self.confirmed()
            if item.category == "laptop" and item.state != LOST
        )

    def _confirm(self, item: Item) -> bool:
        """Number something seen often enough. False if it is something followed before."""
        if not self._believed(item):
            return False
        for other in self.items:
            if other.number and other.observed and _on(item.category, item.box, other):
                item.reason = f"On {_the(other)} already"
                return False
        item.state = VISIBLE
        # In a hand a thing is half hidden, and easily called something else: what turns up where
        # a hand has something like it, unseen, is that thing
        held = [
            i
            for i in self.items
            if i.guided
            and alike(i.category, item.category)
            and np.hypot(*(i.centre - item.centre)) <= IN_HAND * i.size
        ]
        if len(held) == 1:
            self.items.remove(item)
            old = held[0]
            old.box, old.observed, old.guided, old.misses = item.box, True, False, 0
            old.last_seen, old.confidence = item.last_seen, item.confidence
            old.trail.append(item.trail[-1])
            return False
        before = [
            i
            for i in self._gone
            if i.category == item.category
            and np.hypot(*(i.rest.place - self.place(item.centre))) <= RETURN_NEAR * item.size
        ]
        if len(before) == 1:
            old = before[0]
            self._gone.remove(old)
            item.number, item.track, item.first_seen = old.number, old.track, old.first_seen
            item.rest, item.announced, item.numbers = old.rest, old.announced, old.numbers
            return False
        self._numbers[item.category] += 1
        self._tracks += 1
        item.number, item.track = self._numbers[item.category], self._tracks
        item.numbers = {item.category: item.number}
        return True

    def _believed(self, item: Item) -> bool:
        """Whether there is enough to say that something is there, and what it is. Either way
        `reason` says why."""
        kind = KINDS[item.category]
        oversize = item.size > kind.largest * self._diagonal
        needs = kind.start + OVERSIZE * oversize
        often = item.hits >= CONFIRM_HITS and self._clock - item.strong_since >= CONFIRM_SECONDS
        # Seen anew and still called that: then it needn't have been as sure in the whole picture
        agreed = (
            bool(item.look) and item.wholes >= CONFIRM_HITS and item.strength >= needs - AGREEING
            and self._clock - item.first_seen >= CONFIRM_SECONDS
        )  # fmt: skip
        if not often and not agreed:
            if item.strong_since is not None:
                item.reason = f"Seen {item.hits} of {CONFIRM_HITS} times"
            else:
                item.reason = f"Too unsure: {item.strength:.2f}, needs {needs:.2f}"
                if item.look is not None:
                    item.reason += f" (closer look: {item.look:.2f})"
            return False
        first, *others = item.names.most_common(2)
        if others and others[0][1] > CONFLICT * first[1]:
            names = [KINDS[name].title.lower() for name, _ in (first, *others)]
            item.reason = f"Conflicting names: {' or '.join(names)}"
            return False
        if agreed:
            item.reason = "Seen repeatedly, and a closer look agrees"
        elif not item.wholes:
            item.reason = "Seen repeatedly, but only in closer looks"
        elif item.portable and item.look is not None and item.whole < SURE:
            item.reason = (
                f"Not sure enough with a closer look ({item.look:.2f}) as well:"
                f" {item.strength:.2f}, needs {needs - AGREEING:.2f}"
            )
            return False
        elif oversize and item.whole < needs:
            item.reason = f"Too large for a {kind.title.lower()}, unless surer than {needs:.2f}"
            return False
        elif (
            self.looks_closer and item.portable and item.whole < SURE and not item.no_look
            and self._clock - item.strong_since < WAIT_FOR_LOOK
        ):  # fmt: skip
            item.reason = "Waiting for a closer look"
            return False
        else:
            item.reason = "Seen repeatedly"
        return True

    def _rename(self, item: Item, image) -> None:
        """Call something what the evidence is for now, if that is clearly something else."""
        if not item.names:
            return
        now = None if image is None else appearance.colours(image, item.box)
        replaced = (
            self.probabilistic
            and now is not None
            and item.colours is not None
            and float(np.sqrt(now * item.colours).sum()) < OTHER_COLOURS
        )
        name, most = item.names.most_common(1)[0]
        if name == item.category:
            return
        if item.at_face and not self.probabilistic:
            return
        # Against what it is called now, not against all it was ever called besides: a third
        # name takes nothing from the difference between these two
        share = most / (most + item.names[item.category])
        needed = RENAME if close(name, item.category) else RENAME_FAR
        if not replaced and (most < RENAME_LEAST or share < needed):
            item.reason = f"Lately also called a {KINDS[name].title.lower()}"
            return
        if replaced or (
            now is not None
            and item.colours is not None
            and float(np.sqrt(now * item.colours).sum()) < OTHER_COLOURS
        ):
            # Something else is where it was, or in the hand that had it
            self._tracks += 1
            item.track, item.first_seen, item.rest = self._tracks, self._clock, None
            item.colours, item.numbers = now, {}
            if replaced:
                keep_val = item.names[name]
                item.names.clear()
                item.names[name] = keep_val
        self.renamed.append(item)
        if name not in item.numbers:  # called that before, it is that one again
            self._numbers[name] += 1
            item.numbers[name] = self._numbers[name]
        item.category, item.number = name, item.numbers[name]
        item.look, item.reason = None, (
            "Replaced by a different object" if replaced else "Called this more and more clearly"
        )

    def _judge(self, item: Item) -> None:
        """Whether something rests, moves or is lost for now."""
        if not item.number:
            return
        if not item.observed:
            if self._clock - item.last_seen > LOST_AFTER:
                item.state = LOST
            return
        here = np.array(item.trail[-1][1:])
        size = item.size
        recent = np.array([p[1:] for p in item.trail if self._clock - p[0] <= STILL_SECONDS + 0.05])
        long_enough = self._clock - item.trail[0][0] >= STILL_SECONDS and len(recent) >= 3
        spread = np.hypot(*(recent - np.median(recent, axis=0)).T)
        if long_enough and float(np.percentile(spread, 80)) <= STILL * size:
            middle = np.median(recent, axis=0)
            rest = item.rest
            if rest is None or np.hypot(*(rest.place - middle)) > MOVED * size:
                if rest is not None and item.clear and 0.7 <= size / rest.size <= 1.4:
                    far = np.hypot(*(rest.place - middle)) >= ELSEWHERE * size
                    item.moved_from = rest.until if far else None
                since = self._clock - STILL_SECONDS
                shape = (item.box[3] - item.box[1]) / max(item.box[2] - item.box[0], 1)
                item.rest = Rest(middle, size, since, self._clock, shape)
            else:
                rest.until = self._clock
            item.state = STATIONARY
        elif item.rest is not None and np.hypot(*(here - item.rest.place)) > MOVED * size:
            item.state = MOVING
        elif item.rest is None and len(recent) >= 2:
            item.state = MOVING if np.hypot(*(here - recent[0])) > MOVED * size else VISIBLE
        elif item.state == LOST:  # seen again where it rested
            item.state = VISIBLE
        if item.rest is not None and np.hypot(*(here - item.rest.place)) <= STILL * size:
            item.rest.until = self._clock


def _on(category: str, box, item: Item) -> bool:
    """Whether a box of one kind is on a thing, and not on a second one beside it."""
    if overlap(box, item.box) >= SAME_BOX:
        return True
    return alike(category, item.category) and part_of(box, item.box) >= 0.6


def _start(category: str) -> float:
    return KINDS[category].start


def _the(item: Item) -> str:
    if not item.number:
        return "another candidate"
    return f"{KINDS[item.category].title} #{item.number:02d}"


def _size(box) -> float:
    return float(np.hypot(box[2] - box[0], box[3] - box[1]))


def _centre(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def _round_it(box) -> tuple:
    """A box with some of what is around it: a plain thing shows only against that."""
    x, y = (box[2] - box[0]) * 0.35, (box[3] - box[1]) * 0.2
    return (box[0] - x, box[1] - y, box[2] + x, box[3] + y)


def _covered(box, people: list[tuple]) -> float:
    """The largest share of a box that one person's box covers."""
    return max((part_of(box, person) for person in people), default=0.0)
