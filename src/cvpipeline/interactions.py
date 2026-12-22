"""What people do with things: reaching, picking up, holding, carrying, drinking, putting down.

`Interactions` is given, frame by frame, the people being followed with their latest body points
(`room`, `pose`) and the things being followed (`objects`). It remembers a few seconds of where
each hand and thing was, and from that alone says what is going on. There is no learned model
here: every action is a list of `signs`, each seen, not seen, or impossible to check in this
view. How many were seen is told with it, and is a count, never a probability.

What the picture can't show is not claimed:

- A hand in front of a bottle looks like a hand on it. So nothing is held until it has moved with
  the hand, or fingers are seen round something that never stood by itself.
- With two people's hands at one thing, whose movement it follows decides, and if that is not
  clear nobody is said to have it.
- "Drinking" means a container was brought to the mouth and stayed there. What is in it, and
  whether anything was swallowed, can't be seen. A cup hides the hand behind it, and an arm may be
  out of the picture; as cups don't float, one that came up to a mouth counts then too, as weak.
- A point that isn't visible is missing, not at zero, and says nothing either way. So does a
  frame the detector didn't look at.

Distances are in body scales: about the width of that person's shoulders, some 40 cm. Times are
the room's watched seconds, so nothing depends on the frame rate. Positions are places
(`objects`): where they would be had the camera never moved.
"""

import uuid
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .hands import LEFT, RIGHT, SIDES, Hand, HandReader
from .objects import CONTAINERS, LOST, STATIONARY, Item, Items
from .pose import VISIBLE, Pose

# MediaPipe's pose points: per side, the wrist and the rough points of the hand
NOSE, EARS, MOUTH = 0, (7, 8), (9, 10)
SHOULDER, ELBOW = {LEFT: 11, RIGHT: 12}, {LEFT: 13, RIGHT: 14}
WRIST = {LEFT: 15, RIGHT: 16}
HAND_POINTS = {LEFT: (15, 17, 19), RIGHT: (16, 18, 20)}
FACE = slice(0, 11)
HIPS = (23, 24)
UPPER = 25  # the points kept: down to the hips

# What someone does, for as long as it lasts
HOLDING, CARRYING, DRINKING = "holding", "carrying", "drinking"
PHONE_AT_EAR, WITH_PHONE = "phone_at_ear", "using_phone"
READING, AT_LAPTOP = "reading", "using_laptop"
WAVING, HAND_AT_FACE = "waving", "hand_at_face"
TO_MOUTH, AT_HEAD = "hand_to_mouth", "hand_moving_at_head"
REACHING = "reaching"  # shown while it happens; kept as an event
ACTIONS = (
    HOLDING, CARRYING, DRINKING, PHONE_AT_EAR, WITH_PHONE, READING, AT_LAPTOP, WAVING,
    HAND_AT_FACE, TO_MOUTH, AT_HEAD,
)  # fmt: skip
# The one to show when several go on at once, most telling first
FOREMOST = (
    DRINKING, PHONE_AT_EAR, TO_MOUTH, AT_HEAD, WAVING, WITH_PHONE, READING, AT_LAPTOP, REACHING,
    CARRYING, HOLDING, HAND_AT_FACE,
)  # fmt: skip
STRONG, FAIR, WEAK = "strong", "fair", "weak"
BOTH = "both"

MEMORY = 15.0  # seconds of body points and distances kept
FRESH = 0.35  # seconds for which a hand or a box is where it was last seen
TOUCH = 0.25  # body scales from the hand to a thing's box that may be touching it
NEAR = 1.0  # and that is near it
HEAD_ABOVE = 0.25  # a nose nearer than this to the middle of the shoulders isn't one: 0.6 is usual
AWAY = 0.4  # a hand this far away wasn't on it
# Reaching: the hand came this much closer, by its own movement, and this close. If the arm didn't
# stretch it must have come from further
APPROACH, REACH_FELL, REACH_FELL_BENT, REACH_NEAR = 0.2, 0.4, 0.7, 0.4
REACH_WINDOW = 2.0
# Taking: how far a thing must move, and how alike its movement and the hand's must be: 1 for the
# same, 0 for one that stands still
TAKEN, TAKEN_FROM_BODY = 0.25, 0.15
TOGETHER, CLEARLY = 0.5, 0.2
FAR = 0.8  # moved this far beside a hand, it is held even if the whole body moved with it
STATIC_HOLD = 1.2  # seconds with fingers round something that never stood by itself
HELD = 0.5  # a thing in a hand stays this close to it
APART = 0.35  # seconds out of the hand before it was let go
UNSEEN = 3.0  # seconds a thing in a hand may be hidden before it is uncertain that it is there
# Drinking. The mouth is a point, and a bottle at it covers it or stops just short
AT_MOUTH, TOP_BELOW = 0.14, 0.1  # to the box; how far below the mouth its top may be
HAND_TO_MOUTH = 1.2  # the hand holding it, at most this far from the mouth
RAISED = 0.3  # lifted by this much on its way
SIP, SIP_UNSEEN_RISE = 0.5, 1.2  # seconds at the mouth; if nobody saw it come up
SIP_UNSEEN_HAND = 0.8  # if it came up with no hand to be seen on it
LOWERED = 0.5  # seconds away from the mouth that end it
WALK_SECONDS, WALKED = 1.5, 1.2  # moved this far in this long is walking, as is the posture
CROWD = 3  # with more of a kind than this in view, as books on a shelf, new ones aren't told
WAVE = 0.3  # a wave goes at least this far to each side
# Seconds between looks at the fingers of one hand: while it is at something it isn't known to
# have, and otherwise (it has it, or is at the face), when they only confirm what is known
HAND_EVERY, HAND_SETTLED = 0.3, 1.0
ANY_HAND = 0.3  # seconds between looks at anybody's: with several people they take turns


@dataclass(frozen=True)
class Seen:
    """One person in this frame, as the room follows them."""

    track_id: int
    segment_id: str
    since: float  # when that segment began
    box: tuple
    pose: Pose | None  # the latest
    fresh: bool  # whether it was read from this frame
    walking: bool  # their posture
    observed: bool = True


@dataclass(frozen=True)
class Sign:
    text: str
    seen: bool | None  # None: it couldn't be checked in this view


@dataclass(eq=False)
class Doing:
    """Something someone is doing, from `since` until `until`."""

    kind: str
    track_id: int
    segment_id: str
    since: float
    until: float
    item: str | None = None  # an Item's id
    category: str | None = None
    hand: str | None = None  # LEFT, RIGHT or BOTH
    signs: tuple[Sign, ...] = ()
    faint: bool = False  # it rests on something not seen happening
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def quality(self) -> str:
        return quality(self.signs, self.faint)


@dataclass(frozen=True)
class Note:
    """Something that happened, for the timeline."""

    kind: str
    at: float
    began: float
    track_id: int | None = None
    item: str | None = None
    category: str | None = None
    hand: str | None = None
    signs: tuple[Sign, ...] = ()
    faint: bool = False
    doing: str | None = None  # the Doing it begins or ends
    seconds: float | None = None  # how long that lasted

    @property
    def quality(self) -> str | None:
        return quality(self.signs, self.faint) if self.signs else None


@dataclass(eq=False)
class Hold:
    """A thing in somebody's hand."""

    item: Item
    arm: "Arm"  # the hand it is in
    both: bool
    since: float
    signs: tuple[Sign, ...]
    faint: bool
    good: float  # last seen in the hand
    offset: np.ndarray  # from the hand to the thing's centre
    apart: float | None = None  # since when it has been seen out of the hand
    unproven: bool = False  # who holds it has to be seen again: they may be someone else now
    shape: float = 1.0  # height over width of its box, when taken
    raised: bool = False  # it, or the hand, was seen coming up to where it is now

    @property
    def hand(self) -> str:
        return BOTH if self.both else self.arm.side


@dataclass(eq=False)
class Arm:
    side: str
    # (seconds, x, y, shoulder's x and y or nan): places of the middle of the hand
    trail: deque = field(default_factory=deque)
    gaps: dict[Item, deque] = field(default_factory=dict)  # (seconds, body scales) to its box
    away: dict[Item, float] = field(default_factory=dict)  # when it was last clearly not on it
    told: set = field(default_factory=set)  # things it reached, until it leaves them
    going: dict[Item, str] = field(default_factory=dict)  # "approaching" or "reaching" now
    hold: Hold | None = None
    hand: Hand | None = None  # its fingers, when last read, in the frame they were read in
    hand_due: float = 0.0
    hand_place: np.ndarray | None = None  # where the picture was then
    lowered: float = 0.0  # when it was last seen well away from the mouth


@dataclass(eq=False)
class Latch:
    """Something that must last to count, and may be missed for a moment without ending."""

    since: float
    last: float
    doing: Doing | None = None


@dataclass(eq=False)
class Body:
    track_id: int
    segment_id: str
    points: deque = field(default_factory=deque)  # (seconds, (UPPER, 3) places and visibility)
    arms: dict[str, Arm] = field(default_factory=lambda: {side: Arm(side) for side in SIDES})
    scale: float = 0.0
    scales: deque = field(default_factory=deque)
    seen_at: float = 0.0
    walking: bool = False
    box: tuple = ()
    latches: dict = field(default_factory=dict)  # by kind and thing
    mouthfuls: deque = field(default_factory=deque)  # when an empty hand came to the mouth

    def point(self, index: int, clock: float, within: float = FRESH) -> np.ndarray | None:
        """Where a body point is, or None if it isn't seen or that was too long ago."""
        if not self.points or clock - self.points[-1][0] > within:
            return None
        x, y, visible = self.points[-1][1][index]
        return np.array([x, y]) if visible >= VISIBLE else None

    def middle(self, indices: tuple, clock: float) -> np.ndarray | None:
        found = [p for i in indices if (p := self.point(i, clock)) is not None]
        return np.mean(found, axis=0) if found else None

    def palm(self, side: str, clock: float, within: float = FRESH) -> np.ndarray | None:
        trail = self.arms[side].trail
        if not trail or clock - trail[-1][0] > within:
            return None
        return np.array(trail[-1][1:3])


class Interactions:
    """One room's people and things. Not safe to share between threads."""

    def __init__(self, hands: HandReader | None = None):
        self.items = Items()
        self._ended: list[Doing] = []  # not yet taken, to be kept
        self.hands_read = 0  # in the latest frame
        self._hands_due = 0.0
        self._hands = hands
        self._bodies: dict[int, Body] = {}
        self._notes: list[Note] = []
        self._clock = 0.0
        self._camera = np.zeros(2)
        self._unclear: dict[Item, set[int]] = {}  # moved with the hands of more than one person
        self._let_go: dict[tuple[int, Item], tuple[float, str]] = {}  # lately: when, and how
        self._last_held: dict[Item, float] = {}
        self._unannounced: dict[Item, float] = {}  # newly followed: since when
        self._told: set[Item] = set()  # told to be here
        self._hand_by: dict[Item, float] = {}  # when anyone's hand was last near it
        self._watch = False  # whether there is anything here to interact with

    # What the room tells it

    def update(
        self, clock: float, found: list | None, people: list[Seen], image: np.ndarray, camera
    ) -> list[Note]:
        """Take in one frame. `found` is what the detector saw in it, None if it didn't look."""
        self._notes = []
        self._clock, self._camera = clock, np.array(camera, float)
        boxes = [p.box for p in people if p.observed]
        if found is None:
            self.items.skip(clock, camera)
        else:
            new, gone = self.items.update(clock, found, image, camera, boxes)
            self._unannounced.update({item: clock for item in new if item.portable})
            for item in gone:
                self._gone(item)
        for person in people:
            self._follow(person, image.shape[1::-1])
        self._read_hand(image)
        for body in self._bodies.values():
            self._reach(body)
        self._take(found is not None, image, boxes)
        for body in self._bodies.values():
            for arm in body.arms.values():
                if arm.hold is not None:
                    self._keep(body, arm)
        for body in self._bodies.values():
            self._act(body)
        self._announce()
        return self._notes

    def leave(self, track_id: int, at: float) -> None:
        """Someone is no longer followed: what they were doing ended when they were last seen."""
        body = self._bodies.pop(track_id, None)
        if body is None:
            return
        for latch in body.latches.values():
            self._finish(latch, at)
        for arm in body.arms.values():
            if arm.hold is not None:
                arm.hold.item.guided = False
        self._let_go = {k: v for k, v in self._let_go.items() if k[0] != track_id}

    def interrupt(self, forget: bool = False) -> None:
        """Coverage stopped: everything going on ended when last seen, and nothing carries on
        from before the gap to after it but what was at rest. After a long gap, not even that."""
        for track_id, body in list(self._bodies.items()):
            self.leave(track_id, body.seen_at)
        self._unclear.clear()
        self._let_go.clear()
        self.items.interrupt()
        if forget:
            self.items.forget()
            for kept in (self._unannounced, self._told, self._hand_by, self._last_held):
                kept.clear()

    def disown(self, track_id: int, segment_id: str) -> None:
        """Whoever someone was is to be forgotten: what they are doing goes on as `segment_id`'s,
        from now, and nothing more is told of who they were."""
        body = self._bodies.get(track_id)
        if body is None:
            return
        body.segment_id = segment_id
        for latch in body.latches.values():
            if latch.doing is not None:
                latch.since = self._clock
                latch.doing = replace(
                    latch.doing,
                    id=uuid.uuid4().hex,
                    segment_id=segment_id,
                    since=self._clock,
                    until=self._clock,
                )

    def take_ended(self) -> list[Doing]:
        """What ended since this was last asked."""
        ended, self._ended = self._ended, []
        return ended

    def wants_pose(self, track_id: int) -> float | None:
        """How soon someone's next pose is needed to follow what their hands do, in seconds, or
        None if it makes no difference."""
        body = self._bodies.get(track_id)
        if body is None or not self._watch:
            return None
        for arm in body.arms.values():
            close = any(g and g[-1][1] <= NEAR for g in arm.gaps.values())
            if arm.hold is not None or close:
                return 0.0
        return 0.2

    def going_on(self) -> list[Doing]:
        return [
            latch.doing
            for body in self._bodies.values()
            for latch in body.latches.values()
            if latch.doing is not None and latch.doing.until > latch.doing.since
        ]

    # Bodies

    def _follow(self, person: Seen, size: tuple[int, int]) -> None:
        body = self._bodies.get(person.track_id)
        if body is None:
            body = self._bodies[person.track_id] = Body(person.track_id, person.segment_id)
        if body.segment_id != person.segment_id:
            self._renew(body, person)
        if not person.observed:
            return
        body.seen_at, body.walking, body.box = self._clock, person.walking, person.box
        if not person.fresh or person.pose is None:
            return
        points = person.pose.points[:UPPER].astype(float).copy()
        # The model guesses where a head or a hand outside the picture would be, quite surely
        outside = (points[:, :2] <= 0) | (points[:, :2] >= np.array(size) - 1)
        points[outside.any(axis=1), 2] = 0
        points[:, :2] -= self._camera
        body.points.append((self._clock, points))
        _trim(body.points, self._clock - MEMORY)
        height = person.box[3] - person.box[1]
        body.scales.append((self._clock, _scale(points, height)))
        _trim(body.scales, self._clock - 5.0)
        body.scale = float(np.median([s for _, s in body.scales]))
        # With the head out of view the model puts a small one on the chest, or on a hand
        neck = points[[*SHOULDER.values()], :2].mean(axis=0)
        if np.hypot(*(points[NOSE, :2] - neck)) < HEAD_ABOVE * body.scale:
            points[FACE, 2] = 0
        for arm in body.arms.values():
            self._follow_hand(body, arm, points)

    def _follow_hand(self, body: Body, arm: Arm, points: np.ndarray) -> None:
        if points[WRIST[arm.side], 2] < VISIBLE:
            return  # nothing is known of it: not that it is anywhere
        seen = [i for i in HAND_POINTS[arm.side] if points[i, 2] >= VISIBLE]
        hand = points[seen, :2].mean(axis=0)
        shoulder = points[SHOULDER[arm.side]]
        beside = shoulder[:2] if shoulder[2] >= VISIBLE else (np.nan, np.nan)
        arm.trail.append((self._clock, *hand, *beside))
        _trim(arm.trail, self._clock - MEMORY)
        portable = [item for item in self.items.confirmed() if item.portable]
        for item in [i for i in arm.gaps if i not in portable]:
            for kept in (arm.gaps, arm.away, arm.going):
                kept.pop(item, None)
            arm.told.discard(item)
        for item in portable:
            gap = self._gap(hand, item, body.scale)
            gaps = arm.gaps.setdefault(item, deque())
            gaps.append((self._clock, gap))
            if gap <= NEAR:
                self._hand_by[item] = self._clock
            _trim(gaps, self._clock - 5.0)
            if gap >= AWAY:
                arm.away[item] = self._clock
            if gap > NEAR:
                arm.told.discard(item)

    def _gap(self, place: np.ndarray, item: Item, scale: float) -> float:
        """From a place to the nearest edge of a thing's box, in body scales; 0 inside it."""
        x1, y1, x2, y2 = self._place_box(item.box)
        dx = max(x1 - place[0], 0.0, place[0] - x2)
        dy = max(y1 - place[1], 0.0, place[1] - y2)
        return float(np.hypot(dx, dy)) / max(scale, 1e-6)

    def _place_box(self, box: tuple) -> tuple:
        cx, cy = self._camera
        return (box[0] - cx, box[1] - cy, box[2] - cx, box[3] - cy)

    def _renew(self, body: Body, person: Seen) -> None:
        """It is no longer certain that this is who it was. What the old segment was doing ended
        with it; if it is seen to go on, it goes on as the new one's."""
        at = min(person.since, self._clock)
        for latch in body.latches.values():
            doing = latch.doing
            if doing is None:
                continue
            until = min(doing.until, at)
            if until > doing.since:
                self._ended.append(replace(doing, until=until))
            begins = max(at, doing.since)
            latch.since = begins
            latch.doing = replace(
                doing,
                id=uuid.uuid4().hex,
                segment_id=person.segment_id,
                since=begins,
                until=max(begins, doing.until),
            )
        body.segment_id = person.segment_id
        body.points.clear()
        body.scales.clear()
        body.mouthfuls.clear()
        for arm in body.arms.values():
            arm.trail.clear()
            arm.gaps.clear()
            arm.away.clear()
            arm.going.clear()
            arm.told.clear()
            arm.hand = None
            if arm.hold is not None:
                arm.hold.unproven, arm.hold.good = True, self._clock

    # Fingers

    def _read_hand(self, image: np.ndarray) -> None:
        """Look at the fingers of the one hand for which it matters most, if any is due."""
        self.hands_read = 0
        if self._hands is None or self._clock < self._hands_due:
            return
        due = []
        for body in self._bodies.values():
            for arm in body.arms.values():
                hand = body.palm(arm.side, self._clock, 0.05)  # its place in this very frame
                if hand is None or arm.hand_due > self._clock:
                    continue
                nearest = min((g[-1][1] for g in arm.gaps.values() if g), default=np.inf)
                mouth = body.middle(MOUTH, self._clock)
                face = np.inf if mouth is None else np.hypot(*(hand - mouth)) / body.scale
                if arm.hold is not None or nearest <= AWAY or face <= AWAY:
                    due.append((arm.hand_due, body, arm))
        if not due:
            return
        _, body, arm = min(due, key=lambda entry: entry[0])
        self._hands_due = self._clock + ANY_HAND
        had = {id(other.hold.item) for other in body.arms.values() if other.hold is not None}
        unsure = any(g and g[-1][1] <= NEAR and id(i) not in had for i, g in arm.gaps.items())
        arm.hand_due = self._clock + (HAND_EVERY if arm.hold is None and unsure else HAND_SETTLED)
        wrist = body.point(WRIST[arm.side], self._clock)
        if wrist is None:
            return
        others = [
            other.point(WRIST[side], self._clock)
            for other in self._bodies.values()
            for side in SIDES
            if (other, side) != (body, arm.side)
        ]
        others = [o + self._camera for o in others if o is not None]
        found = self._hands.read(image, wrist + self._camera, body.scale, self._clock, others)
        self.hands_read = 1
        if found is not None:
            arm.hand, arm.hand_place = found, self._camera.copy()

    def _fingers_round(self, body: Body, arm: Arm, item: Item) -> bool | None:
        """Whether fingers were just seen bent round a thing. None if they weren't seen, or
        looked otherwise: from most angles a grip can't be told from an open hand."""
        hand = arm.hand
        if hand is None or self._clock - hand.time > 1.0:
            return None
        moved = self._camera - arm.hand_place
        x1, y1, x2, y2 = item.box
        box = (x1 - moved[0], y1 - moved[1], x2 - moved[0], y2 - moved[1])
        round_it = hand.grasp != "open" and hand.tips_in(box, 0.1 * body.scale) >= 3
        return True if round_it else None

    # Reaching

    def _reach(self, body: Body) -> None:
        for arm in body.arms.values():
            arm.going.clear()
            if not arm.trail or arm.trail[-1][0] != self._clock:
                continue
            ready = []
            for item, gaps in arm.gaps.items():
                if arm.hold is not None or self.holder(item) is not None or _at_use(body, item):
                    continue
                if not item.observed and item.rest is None:
                    continue  # nobody knows where it is
                recent = [(t, g) for t, g in gaps if self._clock - t <= REACH_WINDOW]
                gap = recent[-1][1]
                began, far = max(recent, key=lambda pair: (pair[1], pair[0]))
                fell = far - gap
                before = _value_at(recent, self._clock - 0.35)
                closing = before is not None and before - gap >= 0.04
                if fell < APPROACH or not (closing or gap <= TOUCH):
                    continue
                if not self._own_movement(body, arm, item, began, fell):
                    continue
                arm.going[item] = "approaching"
                bent = self._stretched(body, arm, began) is False
                if fell < (REACH_FELL_BENT if bent else REACH_FELL) or gap > NEAR:
                    continue
                arm.going[item] = REACHING
                arrived = len(recent) > 1 and max(gap, recent[-2][1]) <= REACH_NEAR
                if arrived and item not in arm.told:
                    ready.append((gap, item, began, far))
            if not ready:
                continue
            gap, item, began, far = min(ready, key=lambda entry: entry[0])
            others = [g for g, i, _, _ in ready if i is not item and g - gap < 0.15]
            arm.told.update(i for _, i, _, _ in ready)
            the = f"the {item.category}"
            signs = (
                Sign(f"The {arm.side} hand started {_widths(far)} from {the}", True),
                Sign(f"It moved towards {the} by itself, not with the body", True),
                Sign("The arm stretched out", self._stretched(body, arm, began)),
                Sign(f"It came close to {the}", True),
                Sign(f"Nothing else was as near as {the}", not others),
            )
            near = [t for t, g in arm.gaps[item] if t >= began and g <= REACH_NEAR]
            self._note("reached", near[0], began, body, item, arm.side, signs)

    def _own_movement(self, body: Body, arm: Arm, item: Item, since: float, fell: float) -> bool:
        """Whether the hand came closer by moving towards the thing from the shoulder, rather
        than because the whole body, the camera or the thing moved."""
        then, now = _trail_at(arm.trail, since), arm.trail[-1][1:]
        if then is None:
            return False
        moved = np.array(now[:2]) - then[:2]
        shoulder = np.array(now[2:]) - then[2:]
        if np.isfinite(shoulder).all():
            moved = moved - shoulder
        elif body.walking:
            return False
        towards = self.items.place(item.centre) - then[:2]
        length = float(np.hypot(*towards))
        if length < 1e-6:
            return False
        along = float(moved @ towards) / length
        straight = along >= 0.5 * float(np.hypot(*moved))  # within 60 degrees of it
        return straight and along >= 0.5 * fell * body.scale

    def _stretched(self, body: Body, arm: Arm, since: float) -> bool | None:
        then, now = _trail_at(arm.trail, since), np.array(arm.trail[-1][1:])
        if then is None or not np.isfinite([*then, *now]).all():
            return None
        longer = np.hypot(*(now[:2] - now[2:])) - np.hypot(*(then[:2] - then[2:]))
        if longer >= 0.15 * body.scale:
            return True
        bent, before = self._elbow(body, arm.side, self._clock), self._elbow(body, arm.side, since)
        return None if bent is None or before is None else bool(bent - before >= 15)

    def _elbow(self, body: Body, side: str, at: float) -> float | None:
        """The angle at the elbow then, in degrees: 180 for a straight arm."""
        near = min(body.points, key=lambda entry: abs(entry[0] - at), default=None)
        if near is None or abs(near[0] - at) > FRESH:
            return None
        points = near[1][[SHOULDER[side], ELBOW[side], WRIST[side]]]
        if (points[:, 2] < VISIBLE).any():
            return None
        upper, lower = points[0, :2] - points[1, :2], points[2, :2] - points[1, :2]
        size = np.hypot(*upper) * np.hypot(*lower)
        if size < 1e-6:
            return None
        return float(np.degrees(np.arccos(np.clip(upper @ lower / size, -1, 1))))

    # Taking

    def holder(self, item: Item) -> tuple[Body, Arm] | None:
        for body in self._bodies.values():
            for arm in body.arms.values():
                if arm.hold is not None and arm.hold.item is item:
                    return body, arm
        return None

    def _take(self, looked: bool, image: np.ndarray, boxes: list[tuple]) -> None:
        """Whether anything that nobody holds has just been taken in a hand."""
        self._unclear = {}
        portable = [item for item in self.items.confirmed() if item.portable]
        self._watch = bool(portable)
        for item in portable:
            if self.holder(item) is not None:
                continue
            if item.observed:
                if item.clear:
                    self._moved_with(item)
            elif looked and item.rest is not None and item.misses >= 3:
                self._vanished_with(item, image, boxes)

    def _touching(self, item: Item) -> list[tuple[Body, Arm, float]]:
        """The free hands that are at a thing now, and were on it a moment ago."""
        found = []
        for body in self._bodies.values():
            for arm in body.arms.values():
                gaps = arm.gaps.get(item)
                if arm.hold is not None or not gaps or self._clock - gaps[-1][0] > FRESH:
                    continue
                hand = body.palm(arm.side, self._clock)
                if hand is None:
                    continue
                gap = self._gap(hand, item, body.scale)
                close = min(g for t, g in gaps if t >= gaps[-1][0] - 0.7)
                if gap <= HELD and close <= TOUCH:
                    found.append((body, arm, gap))
        return found

    def _moved_with(self, item: Item) -> None:
        options = []
        for body, arm, gap in self._touching(item):
            alike, since, far = self._together(body, arm, item)
            if alike >= TOGETHER:
                options.append((alike, gap, body, arm, since, far))
        if not options:
            self._static(item)
            return
        options.sort(key=lambda option: -option[0])
        alike, gap, body, arm, since, _ = options[0]
        for other, other_gap, rival, *_ in options[1:]:
            if rival is not body and alike - other < CLEARLY and other_gap - gap < CLEARLY:
                self._unclear[item] = {body.track_id, rival.track_id}
                return  # it moves with the hands of both: say nothing until it is clear
        both = any(o[2] is body and o[3] is not arm for o in options[1:])
        rest = item.rest
        stood = (
            rest is not None
            and rest.until - rest.since >= 0.4
            and rest.until >= since - 0.6
            # By itself, and not in someone's hand held still
            and rest.until - self._last_held.get(item, -1.0) >= 0.4
            and not _at_use(body, item)
        )
        arms = [o[3] for o in options if o[2] is body]
        came = [a.away[item] for a in arms if item in a.away]
        the = f"the {item.category}"
        hand = "hands" if both else f"{arm.side} hand"
        fingers = self._fingers_round(body, arm, item)
        if stood and came and len(came) == len(arms):
            signs = (
                Sign(f"The {item.category} was resting before", True),
                Sign(f"The {hand} came to it from further away", True),
                Sign(f"The {item.category} left its place", True),
                Sign(f"It moved together with the {hand}", True),
                Sign("Fingers were round it", fingers),
            )
            self._hold(body, arm, both, item, since, signs, picked_up=True)
        else:
            given = any(i is item and track_id != body.track_id for track_id, i in self._let_go)
            if not given and _perhaps_a_fist(arm, item):
                return
            signs = (
                Sign(f"The {item.category} stays by the {hand}", True),
                Sign(f"It moves together with the {hand}", True),
                Sign("Fingers are round it", fingers),
                Sign("It was in someone else's hand just before", True)
                if given
                else Sign(f"Someone was seen picking {the} up", False),
            )
            self._hold(body, arm, both, item, since, signs)

    def _together(self, body: Body, arm: Arm, item: Item) -> tuple[float, float, float]:
        """How alike a thing's movement and a hand's have been, since when, and how far it went.

        Movement of the whole body doesn't count until it is long: a camera that shakes, or a
        person who shifts beside a table, moves everything in view a little.
        """
        no = (0.0, self._clock, 0.0)
        if self._clock - item.last_seen > FRESH or not item.trail:
            return no
        here = np.array(item.trail[-1][1:])
        rest = item.rest
        if rest is not None:
            if self._where_it_rests(item):
                return no  # however it came there
            since = max(rest.until, item.trail[0][0], self._clock - 2.5)
        else:
            lately = [p for p in item.trail if self._clock - p[0] <= REACH_WINDOW]
            since = max(lately, key=lambda p: np.hypot(p[1] - here[0], p[2] - here[1]))[0]
        before, then = _trail_at(item.trail, since), _trail_at(arm.trail, since)
        if before is None or then is None:
            return no
        now = np.array(arm.trail[-1][1:])
        thing, hand = here - before, now[:2] - then[:2]
        far = float(np.hypot(*thing))
        if far < max(TAKEN * body.scale, 0.3 * item.size):
            return no
        shoulder = now[2:] - then[2:]
        if np.isfinite(shoulder).all():
            by_itself = np.hypot(*(thing - shoulder)) >= TAKEN_FROM_BODY * body.scale
            if not by_itself and far < FAR * body.scale:
                return no
        apart = float(np.hypot(*(hand - thing)))
        alike = 1 - apart / max(float(np.hypot(*hand)), far)
        return max(alike, 0.0), since, far

    def _where_it_rests(self, item: Item) -> bool:
        """Whether a thing stands where it came to rest, or was last seen there."""
        if item.rest is None or not item.trail:
            return False
        moved = np.array(item.trail[-1][1:]) - item.rest.place
        return bool(np.hypot(*moved) <= 0.3 * item.size)

    def _static(self, item: Item) -> None:
        """Something that was never seen anywhere but in a hand, held still."""
        for body, arm, _ in self._touching(item):
            at_mouth = item.category in CONTAINERS and self._at_mouth(body, item, arm)
            came_up = at_mouth and _rise(item.trail) >= RAISED * body.scale
            if (item in arm.away and not came_up) or _perhaps_a_fist(arm, item):
                continue  # it was there without this hand, or is nothing but the hand
            gaps = [(t, g) for t, g in arm.gaps[item] if g > TOUCH]
            began = gaps[-1][0] if gaps else arm.gaps[item][0][0]
            lasted = self._clock - began
            fingers = self._fingers_round(body, arm, item)
            if lasted < (0.8 if at_mouth else STATIC_HOLD) or not (at_mouth or fingers):
                continue
            both = any(
                other is not arm and item not in other.away and other.gaps.get(item)
                and other.gaps[item][-1][1] <= TOUCH
                for other in body.arms.values()
            )  # fmt: skip
            signs = (
                Sign(f"The {item.category} stays by the hand", True),
                Sign("It moved together with the hand", None),
                Sign("Fingers are round it", fingers),
                Sign(f"Someone was seen picking the {item.category} up", False),
            )
            self._hold(body, arm, both, item, began, signs)
            return

    def _vanished_with(self, item: Item, image: np.ndarray, boxes: list[tuple]) -> None:
        """Something no longer found where it stood, since a hand was there and left.

        A hand can hide all of a small thing, and one in a hand is often not detected at all. If
        its place looks different now that no hand is near it, the hand took it. If its place
        looks the same, the detector only missed it.
        """
        spot = self._place_box(self.items.rest_box(item))
        took = []
        for body in self._bodies.values():
            for arm in body.arms.values():
                hand = body.palm(arm.side, self._clock)
                if hand is None:
                    continue
                dx = max(spot[0] - hand[0], 0.0, hand[0] - spot[2])
                dy = max(spot[1] - hand[1], 0.0, hand[1] - spot[3])
                if np.hypot(dx, dy) < 0.6 * body.scale:
                    return  # a hand still hides it
                touched = [t for t, g in arm.gaps.get(item, ()) if g <= TOUCH]
                if arm.hold is None and item in arm.away and touched:
                    if touched[-1] >= item.last_seen - 0.7:
                        took.append((touched[-1], body, arm))
        # From the last touch of all: were each hand's own to expire, the last would be left
        if not took or self._clock - max(at for at, _, _ in took) > 2.0:
            return
        if not self.items.left_its_place(item, image, boxes):
            return
        if len({body.track_id for _, body, _ in took}) > 1:
            self._unclear[item] = {body.track_id for _, body, _ in took}
            return
        at, body, arm = max(took, key=lambda entry: entry[0])
        signs = (
            Sign(f"The {item.category} was resting before", True),
            Sign(f"The {arm.side} hand came to it from further away", True),
            Sign("Its place looks different since the hand left", True),
            Sign(f"The {item.category} was seen moving with the hand", False),
        )
        self._hold(body, arm, False, item, at, signs, picked_up=True, faint=True)

    def _hold(
        self,
        body: Body,
        arm: Arm,
        both: bool,
        item: Item,
        since: float,
        signs: tuple[Sign, ...],
        picked_up: bool = False,
        faint: bool = False,
    ) -> None:
        hand = body.palm(arm.side, self._clock)
        here = self.items.place(item.centre)
        offset = here - hand if item.observed else np.zeros(2)
        x1, y1, x2, y2 = item.box
        shape = item.rest.shape if item.rest is not None else (y2 - y1) / max(x2 - x1, 1)
        arm.hold = Hold(item, arm, both, since, signs, faint, self._clock, offset, shape=shape)
        self._last_held[item] = self._clock
        item.rest = None
        if picked_up and item not in arm.told:  # too quick to have been told as it happened
            arm.told.add(item)
            first = next((t for t, g in arm.gaps[item] if t >= arm.away[item]), since)
            reach = tuple(s for s in signs if "came to it" in s.text or "resting" in s.text)
            self._note("reached", min(first, since), arm.away[item], body, item, arm.side, reach)
        doing = self._begin(body, HOLDING, item, arm.hold.hand, since, signs, faint)
        kind = "picked_up" if picked_up else "holding"
        self._note(kind, since, since, body, item, arm.hold.hand, signs, faint, doing)

    # Keeping, putting down and letting go

    def _keep(self, body: Body, arm: Arm) -> None:
        hold, clock = arm.hold, self._clock
        item = hold.item
        latch = body.latches[(HOLDING, item)]
        hands = {
            side: hand
            for side in SIDES
            if (hand := body.palm(side, clock, 0.6)) is not None
            and (body.arms[side].hold is None or body.arms[side] is arm)
        }
        if clock - body.seen_at > 1.5 or (not hands and clock - hold.good > 2.0):
            self._drop(body, arm, "lost")  # nobody can say where it is now
            return
        if not hands:
            return
        gaps = {side: self._gap(hand, item, body.scale) for side, hand in hands.items()}
        if not item.observed:
            if hold.unproven or clock - hold.good > MEMORY:
                if clock - hold.good > 1.0:
                    self._drop(body, arm, "lost")
                return
            if arm.side in hands:
                item.expect(hands[arm.side] + hold.offset + self._camera)
            return

        self._last_held[item] = clock
        gap = min(gaps.values())
        nearest = min(gaps, key=gaps.get)
        if gap <= HELD:
            if gaps.get(arm.side, np.inf) > HELD:  # passed from one hand to the other
                other = body.arms[nearest]
                arm.hold, other.hold, hold.arm = None, hold, other
                arm = other
            hold.both = all(g <= TOUCH for g in gaps.values()) and len(gaps) == 2
            offset = self.items.place(item.centre) - hands[arm.side]
            hold.offset = 0.7 * hold.offset + 0.3 * offset
            hold.good, hold.apart, hold.unproven = clock, None, False
            latch.last = clock
            latch.doing.until, latch.doing.hand = clock, hold.hand
            fingers = self._fingers_round(body, arm, item)
            if fingers and not any(s.text.startswith("Fingers") and s.seen for s in hold.signs):
                hold.signs = tuple(
                    replace(s, seen=True) if s.text.startswith("Fingers") else s for s in hold.signs
                )
                latch.doing.signs = hold.signs
        elif hold.apart is None:
            hold.apart = clock
        # Put down: it rests, and the hand has left it there
        rest = item.rest
        if item.state == STATIONARY and rest is not None and gap >= TOUCH:
            then = _trail_at(arm.trail, max(rest.since, arm.trail[0][0]))
            now = np.array(arm.trail[-1][1:3])
            if then is not None and np.hypot(*(now - then[:2])) >= 0.25 * body.scale:
                at = max(rest.since, hold.since)
                the = f"The {item.category}"
                signs = (
                    Sign(f"{the} was in the {_hand(hold.hand)}", True),
                    Sign(f"{the} came to rest", True),
                    Sign("The hand moved away from it", True),
                    Sign(f"{the} is still seen there by itself", True),
                )
                self._drop(body, arm, "placed", at)
                self._last_held[item] = at
                self._note("placed_down", at, at, body, item, hold.hand, signs, hold.faint)
                return
        if hold.apart is not None and clock - hold.apart >= APART:
            self._drop(body, arm, "released", hold.good)
            the = f"The {item.category}"
            signs = (
                Sign(f"{the} was in the {_hand(hold.hand)}", True),
                Sign(f"{the} is seen away from the hand", True),
                Sign(f"{the} came to rest", item.state == STATIONARY),
            )
            self._note("released", hold.good, hold.good, body, item, hold.hand, signs, hold.faint)

    def _drop(self, body: Body, arm: Arm, how: str, at: float | None = None) -> None:
        hold, arm.hold = arm.hold, None
        item = hold.item
        item.guided = False
        self._let_go[(body.track_id, item)] = (self._clock, how)
        if how == "placed":
            arm.away[item] = self._clock  # it stands by itself: it can be picked up again
        else:
            arm.away.pop(item, None)
        for key in [k for k in body.latches if k[1] is item]:
            latch = body.latches.pop(key)
            # Holding ended then. What was done with it may have been seen from the hand alone,
            # after the thing itself was last seen
            ended = (hold.good if at is None else at) if key[0] == HOLDING else latch.last
            self._finish(latch, ended, body, item, lost=how == "lost")

    # What someone does with what they hold, or with empty hands

    def _act(self, body: Body) -> None:
        if body.seen_at != self._clock or body.scale <= 0:
            for key, latch in list(body.latches.items()):
                if key[0] != HOLDING and self._clock - latch.last > 1.5:
                    self._finish(body.latches.pop(key), latch.last, body, key[1])
            return
        holds = [arm.hold for arm in body.arms.values() if arm.hold is not None]
        for hold in holds:
            self._carry(body, hold)
            if hold.item.category in CONTAINERS:
                self._drink(body, hold)
        for item in self.items.confirmed():
            if item.category in CONTAINERS and all(hold.item is not item for hold in holds):
                self._drink_unheld(body, item)
        self._use(body, holds)
        self._gestures(body, holds)

    def _during(
        self,
        body: Body,
        kind: str,
        item: Item | None,
        on: bool | None,
        dwell: float,
        linger: float,
        hand: str | None = None,
        signs=None,
        faint: bool = False,
    ) -> Latch | None:
        """Follow whether something is going on: it counts once it lasted `dwell`, and ends once
        it hasn't been seen for `linger`. `on` is None when this frame can't tell, which ends it
        only after longer. `signs` makes the signs of it, given the latch."""
        key = (kind, item)
        latch = body.latches.get(key)
        if on:
            if latch is None:
                latch = body.latches[key] = Latch(self._clock, self._clock)
            latch.last = self._clock
            made = signs(latch) if signs else ()
            if latch.doing is None and self._clock - latch.since >= dwell:
                doing = self._begin(body, kind, item, hand, latch.since, made, faint, latch)
                name = "drinking_started" if kind == DRINKING else "carrying"
                if kind not in (DRINKING, CARRYING):
                    name = "activity"
                self._note(name, latch.since, latch.since, body, item, hand, made, faint, doing)
            elif latch.doing is not None:
                latch.doing.until, latch.doing.signs = self._clock, made
                latch.doing.hand = hand
        elif latch is not None:
            allowed = linger if on is False else max(linger, 1.5)
            if self._clock - latch.last > allowed:
                self._finish(body.latches.pop(key), latch.last, body, item)
                return None
        return latch

    def _carry(self, body: Body, hold: Hold) -> None:
        seen_lately = self._clock - hold.good <= 1.5
        moved = self._body_moved(body, WALK_SECONDS)
        walking = body.walking or (moved is not None and moved >= WALKED)
        the = f"The {hold.item.category}"

        def signs(latch):
            return (
                Sign(f"{the} is in the {_hand(hold.hand)}", True),
                Sign("They are walking", True),
                Sign(f"{the} moves along with them", True),
            )

        self._during(
            body, CARRYING, hold.item, walking and seen_lately, 0.6, 1.0, hold.hand, signs,
            hold.faint,
        )  # fmt: skip

    def _body_moved(self, body: Body, seconds: float) -> float | None:
        """How far the whole body has moved over the last seconds, in body scales: the shoulders
        or the hips, whichever moved less, as someone who only leans keeps their hips where they
        are. None if either wasn't in view."""
        joints = [*SHOULDER.values(), *HIPS]
        seen = [
            (t, p[joints, :2])
            for t, p in body.points
            if self._clock - t <= seconds and (p[joints, 2] >= VISIBLE).all()
        ]
        if len(seen) < 2 or seen[-1][0] - seen[0][0] < 0.5 * seconds:
            return None
        moved = seen[-1][1] - seen[0][1]
        shoulders, hips = moved[:2].mean(axis=0), moved[2:].mean(axis=0)
        return float(min(np.hypot(*shoulders), np.hypot(*hips))) / body.scale

    def _at_mouth(self, body: Body, item: Item, arm: Arm | None = None) -> bool | None:
        """Whether a container is at the mouth, not only near the face. None if either can't be
        placed. Its box reaches the mouth, its top isn't below it, and the hand is up there too,
        if it is known which hand has it."""
        mouth = body.middle(MOUTH, self._clock)
        hand = None if arm is None else body.palm(arm.side, self._clock)
        if mouth is None or (not item.observed and not item.guided):
            return None
        if arm is not None and hand is None:
            return None
        _, top, _, _ = self._place_box(item.box)
        close = self._gap(mouth, item, body.scale) <= AT_MOUTH
        reaches = top <= mouth[1] + TOP_BELOW * body.scale
        lifted = hand is None or np.hypot(*(hand - mouth)) <= HAND_TO_MOUTH * body.scale
        return bool(close and reaches and lifted)

    def _drink_unheld(self, body: Body, item: Item) -> None:
        """A container that came up to the mouth and stays there, with no hand seen to have it."""
        there = self.holder(item) is None and self._at_mouth(body, item)
        if there and (DRINKING, item) not in body.latches:
            there = _rise(item.trail) >= RAISED * body.scale
        if there:
            hands = {
                (other.track_id, side): self._gap(hand, item, body.scale) <= HELD
                for other in self._bodies.values()
                for side in SIDES
                if (hand := other.palm(side, self._clock)) is not None
            }
            own = [by for (track_id, _), by in hands.items() if track_id == body.track_id]
            others = any(by for (track_id, _), by in hands.items() if track_id != body.track_id)
            nearer = any(
                self._at_mouth(other, item) for other in self._bodies.values() if other is not body
            )
            # Both of their hands are seen elsewhere, or somebody else's is there, or it is as
            # much at somebody else's mouth
            there = not (len(own) == 2 and not any(own)) and not others and not nearer
        the = f"The {item.category}"

        def signs(latch):
            return (
                Sign(f"{the} came up to the mouth", True),
                Sign(f"{the} is at the mouth: {self._clock - latch.since:.1f} s so far", True),
                Sign("The hand that holds it is seen", False),
            )

        self._during(body, DRINKING, item, there, SIP_UNSEEN_HAND, LOWERED, None, signs, faint=True)

    def _drink(self, body: Body, hold: Hold) -> None:
        item, side = hold.item, hold.arm.side
        there = self._at_mouth(body, item, hold.arm)
        # Only where the hand should have taken it: a hand round a bottle hides it
        unseen = self._clock - hold.good > 1.0
        if (DRINKING, item) not in body.latches:
            hold.raised = False
        if there and not hold.raised:
            rose = max(_rise(hold.arm.trail), _rise(item.trail))
            hold.raised = bool(rose >= RAISED * body.scale)
        raised = hold.raised
        the = f"The {item.category}"

        def signs(latch):
            lasted = self._clock - latch.since
            bent = self._elbow(body, side, self._clock)
            x1, y1, x2, y2 = item.box
            tilted = None
            if item.observed and hold.shape >= 1.6:  # only something tall shows its tilt
                tilted = True if (y2 - y1) / max(x2 - x1, 1) <= 0.75 * hold.shape else None
            return (
                Sign(f"{the} is in the {_hand(hold.hand)}", True),
                Sign(f"{the} was raised to the mouth", raised),
                Sign("The elbow is bent", None if bent is None else bent <= 110),
                Sign(f"The hand holding it is at the mouth: {lasted:.1f} s so far", True)
                if unseen
                else Sign(f"{the} is at the mouth: {lasted:.1f} s so far", True),
                *((Sign(f"{the} itself is seen there", False),) if unseen else ()),
                Sign(f"{the} was tilted", tilted),
            )

        # Raised a little below the mouth and held there is not drinking, so neither is a top that
        # only passes it: it has to stay. If nobody saw it come up it has to stay for longer.
        dwell = SIP if raised and not unseen else SIP_UNSEEN_RISE
        faint = hold.faint or unseen
        self._during(body, DRINKING, item, there, dwell, LOWERED, hold.hand, signs, faint)

    def _use(self, body: Body, holds: list[Hold]) -> None:
        """Phones, books and laptops: with a hand on them for a while, and the head towards them.
        Whether anyone reads, listens or attends can't be seen."""
        clock = self._clock
        for item in self.items.confirmed():
            if item.category not in ("phone", "book", "laptop"):
                continue
            held = next((h for h in holds if h.item is item), None)
            others = self.holder(item)
            if others is not None and held is None:
                continue
            placed = item.observed or (held is not None and clock - held.good <= UNSEEN)
            touching = [
                arm.side
                for arm in body.arms.values()
                if (g := arm.gaps.get(item)) and clock - g[-1][0] <= FRESH and g[-1][1] <= TOUCH
            ]
            on = held is not None or bool(touching)
            hand = (
                held.hand
                if held is not None
                else (BOTH if len(touching) == 2 else touching[0] if touching else None)
            )
            facing = self._facing(body, item)
            the = f"The {item.category}"

            def signs(latch, the=the, hand=hand, facing=facing, item=item):
                return (
                    Sign(f"A hand is on the {item.category}", True),
                    Sign(f"The head is towards the {item.category}", facing),
                    Sign(f"{the} stayed with them: {clock - latch.since:.0f} s", True),
                )

            if item.category == "laptop":
                self._during(body, AT_LAPTOP, item, on if placed else None, 2.0, 2.0, hand, signs)
                continue
            if item.category == "book":
                state = None if not placed or (on and facing is None) else on and facing
                self._during(body, READING, item, state, 2.0, 1.5, hand, signs)
                continue
            ear = self._at_ear(body, item, touching or ([held.arm.side] if held else []))

            def ear_signs(latch, the=the):
                return (
                    Sign(f"{the} is in a hand", True),
                    Sign(f"{the} is at the ear: {clock - latch.since:.1f} s so far", True),
                )

            self._during(
                body, PHONE_AT_EAR, item, ear if placed else None, 0.8, 1.0, hand, ear_signs
            )
            at_ear = (PHONE_AT_EAR, item) in body.latches
            using = None if not placed or (on and facing is None) else on and facing
            self._during(body, WITH_PHONE, item, False if at_ear else using, 1.5, 1.5, hand, signs)

    def _at_ear(self, body: Body, item: Item, sides: list[str]) -> bool | None:
        ears = [p for i in EARS if (p := body.point(i, self._clock)) is not None]
        if not ears:
            return None
        near = min(self._gap(ear, item, body.scale) for ear in ears) <= 0.2
        hands = [h for side in sides if (h := body.palm(side, self._clock)) is not None]
        up = any(min(np.hypot(*(h - e)) for e in ears) <= 0.6 * body.scale for h in hands)
        return bool(near and up)

    def _facing(self, body: Body, item: Item) -> bool | None:
        """Whether the head points towards a thing, from the nose against the ears. None facing
        the camera, when the picture doesn't show it."""
        nose, ears = body.point(NOSE, self._clock), body.middle(EARS, self._clock)
        if nose is None or ears is None:
            return None
        ahead, towards = nose - ears, self.items.place(item.centre) - nose
        if np.hypot(*ahead) < 0.06 * body.scale or np.hypot(*towards) < 1e-6:
            return None
        cosine = ahead @ towards / (np.hypot(*ahead) * np.hypot(*towards))
        return bool(cosine >= 0.5)

    def _gestures(self, body: Body, holds: list[Hold]) -> None:
        """Movements of an empty hand, by where it is and how it swings."""
        clock, scale = self._clock, body.scale
        held = {hold.arm.side for hold in holds} | {s for h in holds if h.both for s in SIDES}
        busy = any(k[0] in (DRINKING, PHONE_AT_EAR) for k in body.latches)
        mouth, nose = body.middle(MOUTH, clock), body.point(NOSE, clock)
        shoulders = body.middle(tuple(SHOULDER.values()), clock)
        waving = at_face = at_head = to_mouth = None
        swings = 0
        for side, arm in body.arms.items():
            hand = body.palm(side, clock)
            if side in held or hand is None or nose is None:
                continue
            if any(  # a hand on something is not an empty one
                i.observed and g and g[-1][1] <= 0.1 for i, g in arm.gaps.items()
            ):
                continue
            # Something this near that isn't where it stood may well be in it
            empty = not any(
                g and g[-1][1] <= HELD and not self._where_it_rests(i) for i, g in arm.gaps.items()
            )
            to_nose = np.hypot(*(hand - nose)) / scale
            face = to_nose <= 0.55
            at_face = side if face and empty else at_face
            if mouth is not None:
                to_it = np.hypot(*(hand - mouth)) / scale
                if empty and to_it <= 0.45:
                    to_mouth = side
                elif to_it >= NEAR:
                    arm.lowered = clock
            lately = [p for p in arm.trail if clock - p[0] <= 3.0]
            if len(lately) < 5:
                continue
            path = np.array([p[1:3] for p in lately])
            elbow = body.point(ELBOW[side], clock)
            recent = path[-_since(lately, clock - 2.0) :]
            wide, high = np.ptp(recent, axis=0)
            across = _swings(recent[:, 0], WAVE * scale)
            if (
                shoulders is not None and elbow is not None and not face
                and (recent[:, 1] < shoulders[1]).mean() >= 0.8 and hand[1] < elbow[1]
                and wide > high and 3 <= across <= 12
                and not any(g and g[-1][1] <= TOUCH for g in arm.gaps.values())
            ):  # fmt: skip
                waving, swings = side, across
            head = to_nose <= 1.0 and hand[1] < nose[1] + 0.2 * scale
            axis = np.ptp(path, axis=0).argmax()
            near = np.hypot(*(path - nose).T) <= 1.1 * scale
            if head and near.mean() >= 0.9 and _swings(path[:, axis], 0.12 * scale) >= 4:
                at_head, swings = side, _swings(path[:, axis], 0.12 * scale)

        def told(*texts):
            return lambda latch: tuple(Sign(text, True) for text in texts)

        self._during(
            body, WAVING, None, waving is not None, 0.0, 1.0, waving,
            told(f"The {waving} hand is raised", f"It went from side to side {swings} times"),
        )  # fmt: skip
        self._during(
            body, AT_HEAD, None, at_head is not None and not busy, 0.0, 1.5, at_head,
            told(f"The {at_head} hand is at the head", f"It went to and fro {swings} times"),
        )  # fmt: skip
        # An empty hand brought to the mouth again and again, as when eating with the fingers
        if to_mouth is not None and not busy and at_head is None:
            if not body.mouthfuls or body.arms[to_mouth].lowered > body.mouthfuls[-1][1]:
                body.mouthfuls.append([clock, clock])
            body.mouthfuls[-1][1] = clock
        while body.mouthfuls and clock - body.mouthfuls[0][0] > MEMORY:
            body.mouthfuls.popleft()
        brief = [m for m in body.mouthfuls if 0.1 <= m[1] - m[0] <= 2.5]
        self._during(
            body, TO_MOUTH, None, len(brief) >= 3 and to_mouth is not None, 0.0, 6.0, to_mouth,
            told(f"An empty hand came to the mouth {len(brief)} times", "It left again each time"),
        )  # fmt: skip
        self._during(
            body, HAND_AT_FACE, None, at_face is not None and not busy, 0.6, 0.6, at_face,
            told(f"The {at_face} hand is at the face", "Nothing is seen in it"),
        )  # fmt: skip

    # Things by themselves

    def _announce(self) -> None:
        """Things that turned up, once they have stayed, and things moved with nobody seen at it."""
        for item, since in list(self._unannounced.items()):
            if item not in self.items.items:
                del self._unannounced[item]
            elif self._clock - since >= 1.0 and item.observed:
                del self._unannounced[item]
                alike = sum(i.category == item.category for i in self.items.confirmed())
                if item.clarity >= 0.45 and alike <= CROWD:
                    self._told.add(item)
                    self._note("object_observed", since, since, None, item)
        for item in self.items.confirmed():
            left, item.moved_from = item.moved_from, None
            if left is None or not item.portable or self._last_held.get(item, -1.0) >= left - 1:
                continue  # in a hand, which is told already
            if self._hand_by.get(item, -1.0) >= left - 1:  # nothing moves by itself
                self._note("object_moved", self._clock, left, None, item)
        self._let_go = {k: v for k, v in self._let_go.items() if self._clock - v[0] <= 1.0}

    def _gone(self, item: Item) -> None:
        holder = self.holder(item)
        if holder is not None:
            self._drop(*holder, "lost")
        held = self._last_held.pop(item, None) is not None
        told = item in self._told
        self._told.discard(item)
        self._hand_by.pop(item, None)
        self._unannounced.pop(item, None)
        if (told or held) and not item.announced:
            item.announced = True
            body = holder[0] if holder else None
            hand = holder[1].side if holder else None
            self._note("object_gone", item.last_seen, item.last_seen, body, item, hand)

    # Telling

    def _begin(
        self, body: Body, kind: str, item: Item | None, hand, since, signs, faint=False, latch=None
    ) -> Doing:
        doing = Doing(
            kind, body.track_id, body.segment_id, since, self._clock,
            item.id if item else None, item.category if item else None, hand, signs, faint,
        )  # fmt: skip
        if latch is None:
            body.latches[(kind, item)] = Latch(since, self._clock, doing)
        else:
            latch.doing = doing
        return doing

    def _finish(
        self,
        latch: Latch,
        at: float,
        body: Body | None = None,
        item: Item | None = None,
        lost: bool = False,
    ) -> None:
        """`lost` when it was only lost sight of, and not seen to end."""
        doing = latch.doing
        if doing is None:
            return
        lowered = not lost and at >= latch.last
        doing.until = max(doing.since, min(at, latch.last))
        if doing.until > doing.since:
            self._ended.append(doing)  # else it was thought to go on, and wasn't seen again
        if doing.kind == DRINKING and body is not None:
            seconds = doing.until - doing.since
            signs = (
                *(s for s in doing.signs if "so far" not in s.text),
                Sign(f"The {doing.category} was at the mouth for {seconds:.1f} s", True),
                Sign(f"The {doing.category} was lowered again", True if lowered else None),
            )
            self._note(
                "drinking_finished", doing.until, doing.since, body, item, doing.hand, signs,
                doing.faint, doing, seconds,
            )  # fmt: skip

    def _note(
        self, kind, at, began, body, item=None, hand=None, signs=(), faint=False, doing=None,
        seconds=None,
    ) -> None:  # fmt: skip
        self._notes.append(
            Note(
                kind if kind != "activity" else doing.kind,
                at,
                began,
                body.track_id if body else None,
                item.id if item else None,
                item.category if item else None,
                hand,
                tuple(signs),
                faint,
                doing.id if doing else None,
                seconds,
            )
        )

    # What to show now

    def doings(self, track_id: int) -> list[Doing]:
        """What someone is doing, the most telling first."""
        body = self._bodies.get(track_id)
        if body is None:
            return []
        now = [
            latch.doing
            for key, latch in body.latches.items()
            if latch.doing is not None and (key[0] != HOLDING or self._clock - latch.last <= UNSEEN)
        ]
        for arm in body.arms.values():
            towards = [item for item, going in arm.going.items() if going == REACHING]
            for item in sorted(towards, key=lambda i: arm.gaps[i][-1][1])[:1]:
                if arm.gaps[item]:
                    since = max(arm.gaps[item], key=lambda pair: (pair[1], pair[0]))[0]
                    now.append(
                        Doing(
                            REACHING, track_id, body.segment_id, since, self._clock, item.id,
                            item.category, arm.side,
                            (Sign(f"The {arm.side} hand moves towards the {item.category}", True),),
                            id="",
                        )
                    )  # fmt: skip
        return sorted(now, key=lambda doing: FOREMOST.index(doing.kind))

    def fingers(self, track_id: int) -> dict[str, Hand]:
        """The hands read lately, where they were then."""
        body = self._bodies.get(track_id)
        if body is None:
            return {}
        return {
            side: arm.hand
            for side, arm in body.arms.items()
            if arm.hand is not None and self._clock - arm.hand.time <= 0.5
        }

    def relationships(self) -> list[dict]:
        """Each person and thing with something between them now; no entry means nothing."""
        found = []
        for body in self._bodies.values():
            if self._clock - body.seen_at > 1.0 or not body.scale:
                continue
            for item in self.items.confirmed():
                if not item.portable:
                    continue
                relation = self._relation(body, item)
                if relation is not None:
                    found.append(relation)
        return found

    def _relation(self, body: Body, item: Item) -> dict | None:
        holder = self.holder(item)
        near = {
            side: gaps[-1][1]
            for side, arm in body.arms.items()
            if (gaps := arm.gaps.get(item)) and self._clock - gaps[-1][0] <= 0.6
        }
        side = min(near, key=near.get, default=None)
        gap = near.get(side)
        going = {arm.going.get(item) for arm in body.arms.values()}
        let_go = self._let_go.get((body.track_id, item))
        since = None
        if holder is not None and holder[0] is body:
            hold = holder[1].hold
            side, since = hold.hand, hold.since
            kinds = {key[0] for key in body.latches if key[1] is item}
            if self._clock - hold.good > UNSEEN:
                name = "uncertain"  # out of sight for too long to say
            elif self._at_mouth(body, item, hold.arm):
                name = "near_mouth"
            elif PHONE_AT_EAR in kinds:
                name = "near_ear"
            else:
                name = CARRYING if CARRYING in kinds else HOLDING
        elif body.track_id in self._unclear.get(item, ()):
            name = "uncertain"  # as likely somebody else's
        elif let_go is not None and let_go[1] in ("placed", "released"):
            name = "placing_down" if let_go[1] == "placed" else "releasing"
        elif holder is not None or gap is None or item.state == LOST and gap > TOUCH:
            return None
        elif gap <= TOUCH and any(
            arm.gaps.get(item) and self._together(body, arm, item)[0] >= TOGETHER
            for arm in body.arms.values()
            if arm.trail and item.trail and arm.gaps.get(item) and arm.gaps[item][-1][1] <= TOUCH
        ):
            name = "moving_together"
        elif gap <= TOUCH:
            name = "possible_contact"
        elif REACHING in going:
            name = REACHING
        elif "approaching" in going:
            name = "approaching"
        elif gap <= NEAR:
            name = "near"
        else:
            return None
        arm = holder[1] if since is not None else body.arms.get(side)
        hand = None if arm is None else body.palm(arm.side, self._clock, 0.6)
        return {
            "track_id": body.track_id,
            "object": item.id,
            "relation": name,
            "hand": side,
            # Where that hand is in the picture, in pixels
            "hand_at": None if hand is None else [round(float(v), 1) for v in hand + self._camera],
            "since": since,
            "distance": None if gap is None else round(gap, 2),  # body scales
        }


def quality(signs: tuple[Sign, ...], faint: bool = False) -> str:
    """How complete the signs are: a count of what was seen, not how likely it is to be right."""
    seen = sum(sign.seen is True for sign in signs)
    missing = sum(sign.seen is False for sign in signs)
    if faint or seen <= missing:
        return WEAK
    return STRONG if missing == 0 and seen >= 3 else FAIR


def _at_use(body: Body, item: Item) -> bool:
    """Whether someone already has a phone or a book in use, so has no need to reach for it."""
    return any(
        latch.doing is not None and (kind, on) in ((WITH_PHONE, item), (READING, item))
        for (kind, on), latch in body.latches.items()
    )


def _perhaps_a_fist(arm: Arm, item: Item) -> bool:
    """A bare fist is often called a remote control: it is one only if it was seen without that
    hand on it."""
    return item.category == "remote" and item not in arm.away


def _scale(points: np.ndarray, height: float) -> float:
    """The size of a body in pixels, about the width of its shoulders whichever way it faces."""
    sizes = [0.12 * height]
    shoulders = points[list(SHOULDER.values())]
    if (shoulders[:, 2] >= VISIBLE).all():
        sizes.append(float(np.hypot(*(shoulders[0, :2] - shoulders[1, :2]))))
        hips = points[list(HIPS)]
        if (hips[:, 2] >= VISIBLE).all():
            torso = shoulders[:, :2].mean(axis=0) - hips[:, :2].mean(axis=0)
            sizes.append(0.65 * float(np.hypot(*torso)))
    return max(sizes)


def _trim(kept: deque, since: float) -> None:
    while kept and kept[0][0] < since:
        kept.popleft()


def _trail_at(trail, at: float) -> np.ndarray | None:
    """Where something was at a time, between the two moments it was seen around it."""
    before = after = None
    for entry in trail:
        if entry[0] <= at + 1e-6:
            before = entry
        else:
            after = entry
            break
    if before is None:
        return np.array(after[1:]) if after is not None and after[0] - at <= FRESH else None
    if after is None or at - before[0] < 1e-6:
        return np.array(before[1:]) if at - before[0] <= FRESH else None
    if after[0] - before[0] > 2 * FRESH + 0.1:  # not seen for too long to say
        return None
    share = (at - before[0]) / (after[0] - before[0])
    return np.array(before[1:]) * (1 - share) + np.array(after[1:]) * share


def _value_at(pairs: list, at: float) -> float | None:
    found = _trail_at(pairs, at)
    return None if found is None else float(found[0])


def _rise(trail: deque, within: float = 4.0) -> float:
    """How far something has come up from the lowest it was lately, in pixels."""
    lately = [entry[2] for entry in trail if trail[-1][0] - entry[0] <= within]
    return max(lately) - lately[-1] if lately else 0.0


def _since(entries: list, at: float) -> int:
    return max(1, sum(entry[0] >= at for entry in entries))


def _swings(values: np.ndarray, least: float) -> int:
    """How many times something turned back after moving at least `least` one way."""
    turns, direction, extreme = 0, 0, values[0]
    for value in values[1:]:
        if direction >= 0 and value > extreme or direction <= 0 and value < extreme:
            if direction == 0 and abs(value - values[0]) < least:
                continue
            direction = direction or (1 if value > values[0] else -1)
            extreme = value
        elif direction and abs(value - extreme) >= least:
            turns, direction, extreme = turns + 1, -direction, value
    return turns


def _widths(gap: float) -> str:
    return f"{gap:.1f} shoulder widths"


def _hand(side: str) -> str:
    return "hands" if side == BOTH else f"{side} hand"
