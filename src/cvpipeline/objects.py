"""Following things: which bottle is which, whether it rests or moves, and when it was last seen.

`Items` takes the detector's boxes of the things in `scene.TRACKED`, frame by frame, and gives
each one a number that means something only within one monitoring session: Bottle #01, Cup #02.

Things aren't followed as people are (`tracking`). They mostly stay where they are, for hours;
they are small, so between two frames a carried one can jump by more than its own size; and a
hand round one hides half of it. So:

- a box may be matched by where it is, not only by how much it overlaps, and by its size, kind
  and colours together;
- a weak box (scene.WEAK_OBJECT) can continue something already followed, but not start anything;
- small things half hidden by a hand are often taken for one another (a cup raised to the mouth
  is detected as a phone), so a box of another small kind in the same place continues a track,
  which keeps the kind it was confirmed as.

Only a real detection counts as having seen something. When the scheduler skips the detector, or
it finds nothing, `observed` is False, `last_seen` stays where it was, and the box is where the
thing is thought to be: where it last was or, if it is being held, beside the hand.

After it has not been seen for a while a thing is no longer visible and is forgotten, with one
exception: the same kind of thing found again in the very same place, with no other it could be,
gets its number back. Anywhere else it is a new one, because nothing shows that it is the same.

Positions kept over time are where they would be had the camera never moved: `place`.
"""

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import appearance
from .scene import TRACKED, Detection, overlap

TENTATIVE = "tentative"  # not yet seen often enough to be shown
VISIBLE = "visible"  # seen, for too short a time to say whether it rests
STATIONARY, MOVING = "stationary", "moving"
LOST = "temporarily_lost"
GONE = "no_longer_visible"

CONTAINERS = frozenset({"bottle", "cup", "glass"})
# What a person can pick up; the rest is furniture
PORTABLE = CONTAINERS | {"phone", "book", "remote", "laptop", "backpack"}
# Kinds taken for one another, when half hidden or seen from the side
LOOKALIKES = (CONTAINERS | {"phone", "remote"}, frozenset({"book", "laptop"}))

# Confidence from which a box can begin a track. A bare fist is often called a remote, at up to
# 0.5; part of a sofa or a cushion a laptop or a chair; and anything on a shelf a book
START, STARTS = 0.4, {"remote": 0.6, "phone": 0.5, "laptop": 0.5, "book": 0.5}
START_FURNITURE = 0.55
CONFIRM_HITS, CONFIRM_SECONDS = 3, 0.25  # seen this often, over this long, to be shown
TENTATIVE_MISSES = 2
SAME_BOX = 0.6  # IoU from which boxes of lookalikes are one thing, called by several names
WITHIN = 0.85  # share of a box inside another of its kind that makes it a part of that one
REACH, REACH_A_SECOND = 0.6, 1.2  # how far a thing may be from where it was, in its own sizes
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
    scores: dict[str, float]

    @property
    def score(self) -> float:
        return max(self.scores.values())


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
    names: Counter = field(default_factory=Counter)  # confidence so far, by kind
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


def sightings(found: list[Detection]) -> list[Sighting]:
    """The things found in one frame, each once, however many names or part boxes it was given."""
    merged: list[Sighting] = []
    for detection in sorted(found, key=lambda d: -d.confidence):
        category = TRACKED.get(detection.label)
        if category is None:
            continue
        for other in merged:
            if not any(alike_kinds(category, name) for name in other.scores):
                continue
            alike = overlap(detection.bbox, other.box)
            if alike >= SAME_BOX or (
                category in PORTABLE and _within(detection.bbox, other.box) >= WITHIN
            ):
                best = max(other.scores.get(category, 0.0), detection.confidence)
                # A part of it says little about what the whole is
                other.scores[category] = best if alike >= SAME_BOX else best * alike
                break
        else:
            merged.append(Sighting(detection.bbox, {category: detection.confidence}))
    return merged


class Items:
    """Every thing followed in one session. Not safe to share between threads."""

    def __init__(self):
        self.items: list[Item] = []
        self._numbers: Counter = Counter()
        self._gone: list[Item] = []  # lately, resting when last seen
        self._camera = np.zeros(2)  # how far the picture had moved at the latest frame
        self._clock = 0.0

    def confirmed(self) -> list[Item]:
        return [item for item in self.items if item.number]

    def follows(self, thing: Detection) -> bool:
        """Whether a box is on something that is being followed already, and is nothing new."""
        category = TRACKED.get(thing.label)
        return any(_on(category, thing.bbox, item) for item in self.confirmed())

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
    ) -> tuple[list[Item], list[Item]]:
        """Take in one frame the detector really looked at. Returns the things newly followed,
        and those that are no longer visible."""
        self._begin(clock, camera)
        seen = sightings(found)
        matched = self._match(seen, image)
        for item, sighting in matched:
            self._see(item, sighting, image, people)
        taken = {id(sighting) for _, sighting in matched}
        with_item = {id(item) for item, _ in matched}
        gone = self._miss([i for i in self.items if id(i) not in with_item], people)
        for sighting in seen:
            if id(sighting) not in taken and not self._part_of_a_laptop(sighting):
                self._start(sighting, image)
        new = [item for item in self.items if not item.number and self._confirm(item)]
        for item in self.items:
            self._judge(item)
        return new, gone

    def skip(self, clock: float, camera=(0.0, 0.0)) -> None:
        """A frame the detector didn't look at: nothing was seen, and nothing was missed."""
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
        self.items, self._gone = [], []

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
        if not self.items or not seen:
            return []
        never = 1e3
        costs = np.full((len(self.items), len(seen)), never)
        of_a_kind = Counter(item.category for item in self.items if item.colours is not None)
        for row, item in enumerate(self.items):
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
            (self.items[r], seen[c])
            for r, c in zip(rows, columns, strict=True)
            if costs[r, c] < never
        ]

    def _cost(self, item: Item, sighting: Sighting) -> float | None:
        """How unlikely it is that this is that thing, or None if it can't be."""
        if not item.number and sighting.score < 0.75 * _start(item.category):
            return None  # weak boxes only continue what is already followed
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
        elif item.number and any(alike_kinds(item.category, name) for name in sighting.scores):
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
        item.hits += 1
        item.clarity = 0.8 * item.clarity + 0.2 * sighting.score if item.number else sighting.score
        if not item.number:
            for name, score in sighting.scores.items():
                item.names[name] += score
            item.category = item.names.most_common(1)[0][0]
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

    def _miss(self, unseen: list[Item], people: list[tuple]) -> list[Item]:
        gone = []
        for item in unseen:
            item.misses += 1
            if not item.number:
                if item.misses > TENTATIVE_MISSES:
                    self.items.remove(item)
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
        return gone

    def _start(self, sighting: Sighting, image) -> None:
        category = max(sighting.scores, key=sighting.scores.get)
        if sighting.score < _start(category):
            return
        for item in self.items:  # a second box on something already followed is not a second thing
            if item.observed and _on(category, sighting.box, item):
                return
        item = Item(category, sighting.box, self._clock, self._clock, sighting.score)
        item.clarity = sighting.score
        item.names.update(sighting.scores)
        item.trail.append((self._clock, *self.place(item.centre)))
        if image is not None and item.portable:
            item.colours = appearance.colours(image, item.box)
        self.items.append(item)

    def _part_of_a_laptop(self, sighting: Sighting) -> bool:
        """The lid and the keyboard of an open one are often called books."""
        return any(alike_kinds(name, "laptop") for name in sighting.scores) and any(
            _within(sighting.box, item.box) >= WITHIN
            for item in self.confirmed()
            if item.category == "laptop" and item.state != LOST
        )

    def _confirm(self, item: Item) -> bool:
        """Number something seen often enough. False if it is something followed before."""
        if item.hits < CONFIRM_HITS or self._clock - item.first_seen < CONFIRM_SECONDS:
            return False
        item.state = VISIBLE
        # In a hand a thing is half hidden, and easily called something else: what turns up where
        # a hand has something like it, unseen, is that thing
        held = [
            i
            for i in self.items
            if i.guided
            and alike_kinds(i.category, item.category)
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
            item.number, item.first_seen = old.number, old.first_seen
            item.rest, item.announced = old.rest, old.announced
            return False
        self._numbers[item.category] += 1
        item.number = self._numbers[item.category]
        return True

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


def alike_kinds(one: str, other: str) -> bool:
    return one == other or any(one in kinds and other in kinds for kinds in LOOKALIKES)


def _on(category: str, box, item: Item) -> bool:
    """Whether a box of one kind is on a thing, and not on a second one beside it."""
    return alike_kinds(category, item.category) and _within(box, item.box) >= 0.6


def _start(category: str) -> float:
    return STARTS.get(category, START if category in PORTABLE else START_FURNITURE)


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
    return max((_within(box, person) for person in people), default=0.0)


def _within(box, other) -> float:
    """The share of `box` that lies inside `other`."""
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
