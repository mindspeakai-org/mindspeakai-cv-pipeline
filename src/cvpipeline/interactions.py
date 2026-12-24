"""What people do with things: reaching, picking up, holding, carrying, drinking, putting down.

`Interactions` is given, frame by frame, the people being followed with their latest body points
(`room`, `pose`) and the things being followed (`objects`). It remembers a few seconds of where
each hand and thing was, and from that alone says what is going on. There is no learned model
in this: every action is a list of `signs`, each seen, not seen, or impossible to check in this
view. How many were seen is told with it, and is a count, never a probability.

That is one of its `Paths`, and by itself it is Phase 9C. With the others switched on, it also looks
closer for things where a hand is (`closer`), and hears what somebody's movement and pictures of
them come to (`fusion`), so that a drink can be told when no bottle is found. Those need models. One
that can't be loaded is done without.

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

import time
import uuid
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from . import movement_model
from .classifier import UNSURE
from .closer import CloserLook, HandAt, Look
from .fusion import (
    FAIR,
    MOVEMENT,
    PICTURES,
    STRONG,
    SURE,
    THINGS,
    WEAK,
    Case,
    Judgement,
    Paths,
    Visit,
    backed,
    support,
    weighed,
)
from .hands import LEFT, RIGHT, SIDES, Hand, HandReader
from .kinds import CONTAINERS, HANDHELD, HANDLED
from .movement import UPPER, body_scale, describe, inside_only, measure, swings
from .objects import LOST, STATIONARY, Item, Items
from .pose import VISIBLE, Pose
from .video_actions import EVERY, LEAD, LONGEST, OTHER, Answer, VideoReader, picture

if TYPE_CHECKING:  # it trains with scikit-learn, which a device needn't have
    from .custom import Activities

# MediaPipe's pose points: per side, the wrist and the rough points of the hand
NOSE, EARS, MOUTH = 0, (7, 8), (9, 10)
SHOULDER, ELBOW = {LEFT: 11, RIGHT: 12}, {LEFT: 13, RIGHT: 14}
WRIST = {LEFT: 15, RIGHT: 16}
HAND_POINTS = {LEFT: (15, 17, 19), RIGHT: (16, 18, 20)}
FACE = slice(0, 11)
HIPS = (23, 24)

# What someone does, for as long as it lasts
HOLDING, CARRYING, DRINKING = "holding", "carrying", "drinking"
PHONE_AT_EAR, WITH_PHONE = "phone_at_ear", "using_phone"
READING, AT_LAPTOP = "reading", "using_laptop"
WAVING, HAND_AT_FACE = "waving", "hand_at_face"
TO_MOUTH, AT_HEAD = "hand_to_mouth", "hand_moving_at_head"
REACHING = "reaching"  # shown while it happens; kept as an event
# Told only with the paths of Phase 9D
EATING, COMBING, HAND_AT_EAR = "eating", "combing_hair", "hand_at_ear"
HAND_AT_MOUTH = "hand_at_mouth"  # to eat, drink or smoke: it can't be told which
HAND_ON_HEAD = "hand_on_head"  # resting above the ears: on top of the head, or the forehead
CUSTOM = "custom"  # an activity taught at home; its name is the category
ACTIONS = (
    HOLDING, CARRYING, DRINKING, PHONE_AT_EAR, WITH_PHONE, READING, AT_LAPTOP, WAVING,
    HAND_AT_FACE, TO_MOUTH, AT_HEAD, EATING, COMBING, HAND_AT_EAR, HAND_AT_MOUTH, HAND_ON_HEAD,
    CUSTOM,
)  # fmt: skip
# The one to show when several go on at once, most telling first
FOREMOST = (
    CUSTOM, DRINKING, EATING, COMBING, PHONE_AT_EAR, TO_MOUTH, AT_HEAD, WAVING, WITH_PHONE, READING,
    AT_LAPTOP, HAND_AT_MOUTH, HAND_AT_EAR, HAND_ON_HEAD, REACHING, CARRYING, HOLDING, HAND_AT_FACE,
)  # fmt: skip
PLAIN = (HOLDING, CARRYING, HAND_AT_FACE)  # said less about what someone has been doing
# What movement and pictures can tell together, and how it is put
JUDGED = {
    DRINKING: "drinking",
    EATING: "eating",
    COMBING: "hair being combed or brushed",
    HAND_AT_MOUTH: "eating, drinking or smoking, and can't tell which",
}
BOTH = "both"
THINGS_ONLY = Paths(closer=False, movement=False, video=False)  # Phase 9C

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
# A closer look for what is in a hand: this long after the last, twice as long after each that
# showed nothing new, up to the longest; and never two hands sooner than this one after the other.
# At things the whole picture is unsure of the same way, but seldom again once it has been done
LOOK_EVERY, LOOK_LONGEST, ANY_LOOK = 0.6, 4.0, 0.3
LOOK_AGAIN, LOOK_AGAIN_LONGEST = 2.0, 16.0
LOOK_SHARE = 0.5  # of the time at most: on a slow computer the people are waiting for the rest
ASKED = 2.0  # seconds for which everything is worth a look, once somebody asks for that
TOGETHER_HANDS = 1.2  # body scales between two hands for one look to do for both
UNSEEN_HAND = 1.0  # seconds out of sight after which a hand that is back is worth a look
BUSY = 0.5  # body scales a hand moved over the last second and a half, to be worth it
RAISED_HAND = 1.6  # body scales from the nose within which a hand may be up to something there
HELD_UP = 0.3  # and above its elbow, as when showing something
# Body scales from the mouth to a thing that a hand is likely to hide there, and for how long it
# is thought to: something held in front of a face for longer is being shown
AT_FACE, AT_FACE_SECONDS = 0.5, 4.0
MOVES_EVERY = 0.5  # seconds between looks at how somebody moves
# What was taught at home is asked this often what the video model's latest answer looks like, and
# of its last answers so many must agree: to begin, and to go on
VOTE_EVERY = 0.5
VOTES, ENOUGH, STILL = 5, 4, 2
# Watching somebody with the video model: while a hand is up, and for this long after. Whoever has
# a hand out of view may have it up, so they are watched for a while every so often. With both in
# view and down there is nothing to see, unless something was taught at home, which may be done
# with the hands anywhere: then whoever there is room for is watched. And no more people than this
# at once
WATCH_ON, BACKGROUND, BACKGROUND_FOR, WATCHED = 2.0, 10.0, 4.0, 2
AT_EAR, EAR_SECONDS = 0.55, 1.5
# A hand this many body scales above the ears is on the head, not at an ear: the top of a head is
# about a third of one above them, so a hand resting there is as near an ear as one held to it
ABOVE_EARS = 0.25
# "Touched their face" waits this long while the video model may still see what for, and this long
# with a hand by the ear, where it may stay
WAIT_FOR_PICTURES, WAIT_BY_EAR = 1.2, 1.6
LINGER = 2.0  # seconds the pictures may be less sure of something for, while the hand stays
# And what may be between one time a hand comes up and the next for it to be the same: a bite, or a
# stroke of the brush, follows another. Whoever puts a cup down has drunk
BETWEEN = {EATING: 6.0, COMBING: 3.0}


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
    level: str | None = None  # how well supported, where several kinds of evidence were weighed
    source: str = THINGS  # the paths it was told from, joined by "+"

    @property
    def quality(self) -> str:
        return self.level or quality(self.signs, self.faint)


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
    level: str | None = None

    @property
    def quality(self) -> str | None:
        return self.level or (quality(self.signs, self.faint) if self.signs else None)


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
    look_due: float = 0.0  # when to look closer at it again
    look_wait: float = LOOK_EVERY
    look_turn: int = 0  # how many showed nothing: each time it is a square of another size
    look_at: tuple | None = None  # what the last one cut off


@dataclass(eq=False)
class Latch:
    """Something that must last to count, and may be missed for a moment without ending."""

    since: float
    last: float
    doing: Doing | None = None
    hand: str | None = None  # and the signs, when it was last seen
    signs: tuple[Sign, ...] = ()
    pictures: bool | None = None  # what the video model said of it, once it had something to say
    visit: Visit | None = None  # the hand's, that it is told of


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
    case: Case = field(default_factory=Case)  # what movement and pictures make of them
    moves_due: float = 0.0
    votes: deque = field(default_factory=lambda: deque(maxlen=VOTES))  # on taught activities
    pictures: deque = field(default_factory=lambda: deque(maxlen=LEAD))  # the latest
    picture_due: float = 0.0
    raised_at: float = -np.inf  # when a hand was last up at the head
    watched: str | None = None  # the segment the video model has been shown, while it is
    watched_at: float = -np.inf  # when its look at them began
    background_at: float = -np.inf  # when it last began to be shown them only in case
    done: Doing | None = None  # the last thing they did that was more than having or touching

    def point(self, index: int, clock: float, within: float = FRESH) -> np.ndarray | None:
        """Where a body point is, or None if it isn't seen or that was too long ago."""
        if not self.points or clock - self.points[-1][0] > within:
            return None
        x, y, visible = self.points[-1][1][index]
        return np.array([x, y]) if visible >= VISIBLE else None

    def middle(self, indices: tuple, clock: float, within: float = FRESH) -> np.ndarray | None:
        found = [p for i in indices if (p := self.point(i, clock, within)) is not None]
        return np.mean(found, axis=0) if found else None

    def palm(self, side: str, clock: float, within: float = FRESH) -> np.ndarray | None:
        trail = self.arms[side].trail
        if not trail or clock - trail[-1][0] > within:
            return None
        return np.array(trail[-1][1:3])


class Interactions:
    """One room's people and things. Not safe to share between threads."""

    def __init__(
        self,
        hands: HandReader | None = None,
        paths: Paths = THINGS_ONLY,
        closer: CloserLook | None = None,
        video: VideoReader | None = None,
        taught: "Activities | None" = None,
        moves: movement_model.MovementModel | None = None,
    ):
        # What is switched on, and what is taught at home, may be changed at any time. It counts
        # from the next frame
        self.paths = self._on = paths
        self.taught = self._learned = taught
        self._moves = moves  # None: the one shipped
        self._closer, self._video = closer, video
        self.looks = 0  # closer looks in the latest frame
        self.looked: list[Look] = []  # and what came of them
        # For trying things out: whether the whole picture counts, and whether to look at every
        # hand, up to something or not
        self.whole, self.eager = True, False
        self._asked = -np.inf
        self.costs: dict[str, float] = {}  # milliseconds the latest frame took, by path
        self._look_due = 0.0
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

    def look_now(self) -> None:
        """Somebody wants to know what is there: look closer at every hand and candidate."""
        self._asked = self._clock
        for body in self._bodies.values():
            for arm in body.arms.values():
                arm.look_due, arm.look_wait, arm.look_turn = 0.0, LOOK_EVERY, 0
        self._look_due = 0.0

    def update(
        self, clock: float, found: list | None, people: list[Seen], image: np.ndarray, camera
    ) -> list[Note]:
        """Take in one frame. `found` is what the detector saw in it, None if it didn't look."""
        self._notes = []
        self._clock, self._camera = clock, np.array(camera, float)
        boxes = [p.box for p in people if p.observed]
        self.looks = self.hands_read = 0
        self.looked = []
        self.costs = {}
        if self.paths != self._on or self.taught is not self._learned:
            self._switch()
        self.items.looks_closer = (
            self.paths.objects and self.paths.closer
            and self._closer is not None and self._closer.problem is None
        )  # fmt: skip
        if found is not None and not self.whole:
            found = []
        if found is not None and self.items.looks_closer:
            with self._timed("closer_ms"):
                self._look_closer(people, image, [thing.bbox for thing in found])
        if found is None:
            self.items.skip(clock, camera)
        else:
            self._hidden_at_faces()
            closer = [thing for look in self.looked for thing in look.found]
            looked = [look.place for look in self.looked if look.cut is None]
            new, gone = self.items.update(clock, found, image, camera, boxes, closer, looked)
            self._unannounced.update({item: clock for item in new if item.portable})
            for item in self.items.renamed:
                self._renamed(item)
            for item in gone:
                self._gone(item)
        for person in people:
            self._follow(person, image.shape[1::-1])
        if self.paths.objects:
            self._read_hand(image)
            for body in self._bodies.values():
                self._reach(body)
            self._take(found is not None, image, boxes)
            for body in self._bodies.values():
                for arm in body.arms.values():
                    if arm.hold is not None:
                        self._keep(body, arm)
        if self.paths.bodies:
            for body in self._bodies.values():
                self._follow_case(body)
        if self.paths.movement:
            with self._timed("movement_ms"):
                for body in self._bodies.values():
                    self._measure(body)
        if self.paths.video:
            with self._timed("video_ms"):
                self._watch_people(people, image)
        for body in self._bodies.values():
            self._act(body)
        self._announce()
        return self._notes

    @contextmanager
    def _timed(self, name: str):
        began = time.perf_counter()
        yield
        self.costs[name] = 1000 * (time.perf_counter() - began)

    def _switch(self) -> None:
        """Ways of recognising were switched on or off: what was told from one that is off now
        ends, and evidence is gathered afresh."""
        paths = self._on = self.paths
        if self.taught is not self._learned:
            self._learned = self.taught
            for body in self._bodies.values():
                latch = body.latches.pop((CUSTOM, None), None)
                if latch is not None:
                    self._finish(latch, latch.last, body)
        on = {THINGS: paths.objects, MOVEMENT: paths.movement, PICTURES: paths.video}
        for body in self._bodies.values():
            self._begin_anew(body)
            for arm in body.arms.values():
                if not paths.objects:
                    arm.going.clear()
                    if arm.hold is not None:
                        self._drop(body, arm, "lost")
            for (kind, item), latch in list(body.latches.items()):
                told_from = latch.doing.source.split("+") if latch.doing is not None else ()
                stays = paths.objects if item is not None else all(on[path] for path in told_from)
                if not stays:
                    self._finish(body.latches.pop((kind, item)), latch.last, body, item, lost=True)

    def leave(self, track_id: int, at: float) -> None:
        """Someone is no longer followed: what they were doing ended when they were last seen."""
        body = self._bodies.pop(track_id, None)
        if body is None:
            return
        self._begin_anew(body)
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
            if self._video is not None:
                self._video.reset()
            for kept in (self._unannounced, self._told, self._hand_by, self._last_held):
                kept.clear()

    def disown(self, track_id: int, segment_id: str) -> None:
        """Whoever someone was is to be forgotten: what they are doing goes on as `segment_id`'s,
        from now, and nothing more is told of who they were."""
        body = self._bodies.get(track_id)
        if body is None:
            return
        self._begin_anew(body)
        body.done = None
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
        if self.eager:
            return 0.0
        if body is None or not (self.paths.objects and self._watch or self.paths.bodies):
            return None
        if self._clock - body.raised_at <= 1.0:
            return 0.0  # whatever is in the hand, seen or not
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
        inside_only(points, size)
        points[:, :2] -= self._camera
        body.points.append((self._clock, points))
        _trim(body.points, self._clock - MEMORY)
        height = person.box[3] - person.box[1]
        body.scales.append((self._clock, body_scale(points, height)))
        _trim(body.scales, self._clock - 5.0)
        body.scale = float(np.median([s for _, s in body.scales]))
        # With the head out of view the model puts a small one on the chest, or on a hand
        neck = points[[*SHOULDER.values()], :2].mean(axis=0)
        if np.hypot(*(points[NOSE, :2] - neck)) < HEAD_ABOVE * body.scale:
            points[FACE, 2] = 0
        for arm in body.arms.values():
            self._follow_hand(body, arm, points)

    def _follow_case(self, body: Body) -> None:
        """Whether a hand is up at the head, with what in it: what movement and pictures are
        heard about."""
        clock = self._clock
        if not body.points or body.points[-1][0] != clock or body.scale <= 0:
            return
        nose, mouth = body.point(NOSE, clock), body.middle(MOUTH, clock)
        for side in SIDES:
            hand = body.palm(side, clock, 0.0)
            if hand is None or mouth is None:
                body.case.follow(clock, side, None)
                continue
            if nose is not None and np.hypot(*(hand - nose)) <= RAISED_HAND * body.scale:
                body.raised_at = clock
            gap = float(np.hypot(*(hand - mouth))) / body.scale
            thing = self._in_hand(body, side)
            raised = thing is not None and thing.category in CONTAINERS
            raised = raised and bool(self._at_mouth(body, thing, body.arms[side]))
            body.case.follow(clock, side, gap, self._elbow(body, side, clock), thing, raised)

    def _in_hand(self, body: Body, side: str) -> Item | None:
        """What is seen to be in a hand, or right at it and not where it stood."""
        if not self.paths.objects:
            return None
        for arm in body.arms.values():
            if arm.hold is not None and (arm.side == side or arm.hold.both):
                return arm.hold.item
        hand = body.palm(side, self._clock)
        near = {
            item: (gaps[-1][1], np.hypot(*(np.array(item.trail[-1][1:]) - hand)))
            for item, gaps in body.arms[side].gaps.items()
            if item.observed and gaps and gaps[-1][0] == self._clock and gaps[-1][1] <= TOUCH
            and not self._where_it_rests(item)
        }  # fmt: skip
        return min(near, key=near.get, default=None)

    def _begin_anew(self, body: Body) -> None:
        """Forget what movement and pictures made of someone: it may be someone else from now."""
        if body.watched is not None:
            self._video.forget(body.watched)
        body.watched = None
        body.case = Case()
        body.votes.clear()
        body.pictures.clear()
        body.raised_at = -np.inf
        for latch in body.latches.values():
            latch.visit = latch.pictures = None

    def _follow_hand(self, body: Body, arm: Arm, points: np.ndarray) -> None:
        if points[WRIST[arm.side], 2] < VISIBLE:
            return  # nothing is known of it: not that it is anywhere
        seen = [i for i in HAND_POINTS[arm.side] if points[i, 2] >= VISIBLE]
        hand = points[seen, :2].mean(axis=0)
        shoulder = points[SHOULDER[arm.side]]
        beside = shoulder[:2] if shoulder[2] >= VISIBLE else (np.nan, np.nan)
        arm.trail.append((self._clock, *hand, *beside))
        _trim(arm.trail, self._clock - MEMORY)
        handled = self._handled()
        for item in [i for i in arm.gaps if i not in handled]:
            for kept in (arm.gaps, arm.away, arm.going):
                kept.pop(item, None)
            arm.told.discard(item)
        for item in handled:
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

    def _handled(self) -> list[Item]:
        """The things that something is told of when hands have to do with them."""
        return [item for item in self.items.confirmed() if item.category in HANDLED]

    def _hidden_at_faces(self) -> None:
        """Mark what is up at a face: what it is called there says little of what it is."""
        mouths = [
            (mouth, body.scale)
            for body in self._bodies.values()
            if body.scale > 0 and (mouth := body.middle(MOUTH, self._clock, 1.0)) is not None
        ]
        for item in self.items.confirmed():
            if any(self._gap(mouth, item, scale) <= AT_FACE for mouth, scale in mouths):
                item.face_since = min(item.face_since, self._clock)
            else:
                item.face_since = np.inf
            item.at_face = 0 <= self._clock - item.face_since <= AT_FACE_SECONDS

    def _renamed(self, item: Item) -> None:
        """A thing turned out to be something else. What was told of it as what it seemed ends."""
        for body in self._bodies.values():
            for arm in body.arms.values():
                if arm.hold is not None and arm.hold.item is item:
                    self._drop(body, arm, "lost")
                for kept in (arm.gaps, arm.away, arm.going):
                    kept.pop(item, None)
                arm.told.discard(item)
            for key in [key for key in body.latches if key[1] is item]:
                self._finish(body.latches.pop(key), self._clock, body, item, lost=True)
        self._told.discard(item)
        self._unannounced[item] = self._clock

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
        self._begin_anew(body)
        body.done = None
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

    # Things too small for the whole picture

    def _look_closer(self, people: list[Seen], image: np.ndarray, seen: list[tuple]) -> None:
        """One closer look, if any is due: at whatever has waited longest for it. That is a hand
        with something that isn't known, or a candidate. It comes before things are followed, so
        its hand is where this very frame's pose has it."""
        clock = self._clock
        if clock < self._look_due:
            return
        asked = clock - self._asked <= ASKED
        hands: list[tuple[Body, Arm, HandAt]] = []
        due: list[tuple[float, Body, Arm, HandAt]] = []
        for person in people:
            body = self._bodies.get(person.track_id)
            if body is None or body.segment_id != person.segment_id or body.scale <= 0:
                continue
            if not person.fresh or person.pose is None:
                continue
            points = person.pose.points
            for side, arm in body.arms.items():
                if points[WRIST[side], 2] < VISIBLE:
                    continue
                hand = _hand_at(side, points, body.scale)
                hands.append((body, arm, hand))
                if not (asked or self.eager or self._busy_hand(body, arm, hand.point, points)):
                    arm.look_wait, arm.look_turn, arm.look_at = LOOK_EVERY, 0, None
                elif self._known_by(arm, hand) and not asked:  # a look once that isn't seen
                    arm.look_wait, arm.look_due, arm.look_turn = LOOK_EVERY, clock, 0
                elif arm.look_due <= clock:
                    due.append((arm.look_due, body, arm, hand))
        # A candidate has waited since it was first seen, or since the last look at it
        unsure = [(self._due(item), item) for item in self.items.unsure()]
        unsure = [(at, item) for at, item in unsure if at <= clock or asked and item.looked < clock]
        first = min(due, key=lambda entry: entry[0], default=None)
        candidate = min(unsure, key=lambda entry: entry[0], default=None)
        known = [*seen, *(item.box for item in self.items.items)]
        if candidate is not None and (first is None or candidate[0] <= first[0]):
            item = candidate[1]
            where = item.larger or item.box
            look = self._closer.at(image, where, [hand for *_, hand in hands], known)
            # The time counts though nothing was seen: something large, or blurred, or cut off
            item.looked = clock
            item.larger = None if look is None else look.cut
            if look is None:
                item.no_look = not self._closer.shows_more(image.shape, where)
                return
            self._took(replace(look, why="asked" if asked else "candidate"))
            self._look_due = clock + self._pause(look)
        elif first is not None:
            _, body, arm, hand = first
            both = [
                (other, at)
                for whose, other, at in hands
                if whose is body and other is not arm
                and np.hypot(*(at.point - hand.point)) <= TOGETHER_HANDS * body.scale
                and not self._known_by(other, at)
            ]  # fmt: skip
            around = [hand, *(at for _, at in both)]
            if arm.look_at is not None:
                look = self._closer.at(image, arm.look_at, around, known)
            else:
                look = self._closer.by_hand(image, around, arm.look_turn, known)
            for one in (arm, *(other for other, _ in both)):
                self._next_look(one, look)
            if look is not None:
                self._took(replace(look, why="asked" if asked else "hand", track_id=body.track_id))

    def _took(self, look: Look) -> None:
        self.looked, self.looks = [look], 1

    def _next_look(self, arm: Arm, look: Look | None) -> None:
        """When to look at a hand again, and how."""
        clock = self._clock
        arm.look_at = None if look is None else look.cut
        if look is not None and any(not self.items.follows(thing) for thing in look.found):
            # Again at once: it takes a few sightings to be believed
            arm.look_wait, arm.look_due = LOOK_EVERY, clock
            return
        arm.look_turn += 1
        arm.look_due = clock + arm.look_wait
        arm.look_wait = LOOK_EVERY if self.eager else min(2 * arm.look_wait, LOOK_LONGEST)
        if look is not None:
            self._look_due = clock + self._pause(look)

    def _pause(self, look: Look) -> float:
        """How long to leave the detector to the whole picture after a look."""
        return max(ANY_LOOK, look.took / 1000 * (1 - LOOK_SHARE) / LOOK_SHARE)

    def _due(self, item: Item) -> float:
        """When a candidate is due a look: at once, and then ever more seldom."""
        if not item.looks and item.looked < item.first_seen:
            return item.first_seen
        first = LOOK_AGAIN if item.strong_since is None else LOOK_EVERY
        return item.looked + min(first * 2 ** max(item.looks - 1, 0), LOOK_AGAIN_LONGEST)

    def _busy_hand(self, body: Body, arm: Arm, hand: np.ndarray, points: np.ndarray) -> bool:
        """Whether a hand does something that a thing may be part of: it is up at the head or held
        up, has just come into view, or has just moved by itself."""
        up = points[NOSE, 2] >= VISIBLE and (
            np.hypot(*(hand - points[NOSE, :2])) <= RAISED_HAND * body.scale
        )
        elbow = points[ELBOW[arm.side]]
        if up or elbow[2] >= VISIBLE and elbow[1] - hand[1] >= HELD_UP * body.scale:
            return True
        if arm.trail and self._clock - arm.trail[-1][0] >= UNSEEN_HAND:
            return True
        lately = [p for p in arm.trail if self._clock - p[0] <= 1.5]
        if len(lately) < 3:
            return False
        path = np.array(lately)[:, 1:]
        by_itself = path[:, :2] - path[:, 2:]
        by_itself = by_itself[np.isfinite(by_itself).all(axis=1)]
        return len(by_itself) >= 3 and bool(
            np.hypot(*np.ptp(by_itself, axis=0)) >= BUSY * body.scale
        )

    def _known_by(self, arm: Arm, hand: HandAt) -> bool:
        """Whether what is in a hand, or at it, is being seen without looking closer."""
        lately = self._clock - 0.4
        if arm.hold is not None:
            return arm.hold.item.last_seen >= lately
        place = hand.point - self._camera
        return any(
            item.last_seen >= lately and self._gap(place, item, hand.scale) <= TOUCH
            for item in self.items.confirmed()
            if item.category in HANDHELD or item.category in HANDLED
        )

    # Movement and pictures

    def _measure(self, body: Body) -> None:
        """How someone has been moving, now and then, and what that looks like."""
        if body.seen_at != self._clock or self._clock < body.moves_due or body.scale <= 0:
            return
        body.moves_due = self._clock + MOVES_EVERY
        signals = measure(body.points, self._clock, body.scale)
        movement = describe(signals)
        if signals.known < 1.0 or not movement.seen:
            body.case.moved(self._clock, None, {})
            return
        moves = self._moves or movement_model.shipped()
        body.case.moved(self._clock, movement, moves.shares(movement))

    def _watch_people(self, people: list[Seen], image: np.ndarray) -> None:
        """Show the video model whoever has a hand up, and now and then somebody else. It works by
        itself, so what it says now is about a moment ago. What was taught at home is asked what
        that looks like."""
        video, clock = self._video, self._clock
        if video is None or video.problem is not None:
            return
        self.costs["video_model_ms"] = video.took  # for one picture, beside the frames
        fresh = []
        for person in people:
            body = self._bodies[person.track_id]
            if body.watched is not None:
                answer = video.answer(body.watched)
                body.case.saw(answer)
                self._vote(body, answer)
            if not person.observed or clock + 1e-6 < body.picture_due or body.scale <= 0:
                continue
            if not body.points or clock - body.points[-1][0] > FRESH:
                continue
            # Where the pose model puts them, even outside the picture: so was the head taught
            neck = body.points[-1][1][[*SHOULDER.values()], :2].mean(axis=0)
            others = [p.box for p in people if p is not person]
            shown = picture(image, neck + self._camera, body.scale, person.box, others)
            if shown is None:
                continue
            body.picture_due = max(body.picture_due + EVERY, clock)
            body.pictures.append((clock, shown))
            fresh.append(body)
        chosen = self._to_watch()
        for body in self._bodies.values():
            if body not in chosen:
                if body.watched is not None:
                    video.forget(body.watched)
                    body.watched = None
            elif body.watched is None or body.case.lost_on(clock):
                body.watched = body.segment_id
                body.case.answers.clear()  # those were about something else
                self._look_anew(body)
            elif clock - body.watched_at >= LONGEST:
                self._look_anew(body)  # what it said goes on counting until it says more
            elif body in fresh:
                video.show(body.watched, *body.pictures[-1])

    def _look_anew(self, body: Body) -> None:
        """Have the video model begin again with someone, from their latest few pictures: those
        from just before a hand came up, or the end of a look that has lasted long enough."""
        self._video.forget(body.watched)
        body.watched_at = self._clock
        for at, shown in body.pictures:
            self._video.show(body.watched, at, shown)

    def _vote(self, body: Body, answer: Answer | None) -> None:
        """What was taught at home makes of the video model's latest answer, every so often."""
        if self.taught is None or answer is None or answer.seen is None:
            return
        if body.votes and answer.at < body.votes[-1][0] + VOTE_EVERY:
            return
        [found] = self.taught.predict(answer.seen[None])
        body.votes.append((answer.at, found.label))

    def _to_watch(self) -> list[Body]:
        """Whose pictures are worth looking at: hands that are up, those watched already first, so
        that nobody is left half way. If there is room, one of those with a hand out of view, in
        turn. With something taught at home switched on it is anybody else there is room for, for
        as long as nobody waits for their turn."""
        clock = self._clock
        there = [b for b in self._bodies.values() if b.pictures and clock - b.seen_at <= FRESH]
        up = [b for b in there if clock - b.raised_at <= WATCH_ON]
        up = sorted(up, key=lambda b: (b.watched is None, -b.raised_at))[:WATCHED]
        rest = [b for b in there if b not in up]
        room, wait = WATCHED - len(up), 0.0
        if self.taught is None:
            rest = [b for b in rest if not b.case.elsewhere(clock - 1.0, clock)]
            room, wait = min(room, 1), BACKGROUND
        turn = [b for b in rest if clock - b.background_at <= BACKGROUND_FOR][:room]
        due = [b for b in rest if b not in turn and clock - b.background_at >= wait]
        for body in sorted(due, key=lambda b: b.background_at)[: room - len(turn)]:
            body.background_at = clock
            turn.append(body)
        return up + turn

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
        handled = self._handled()
        self._watch = bool(handled)
        for item in handled:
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
        if self.paths.objects:
            for hold in holds:
                self._carry(body, hold)
                if hold.item.category in CONTAINERS:
                    self._drink(body, hold)
            for item in self.items.confirmed():
                if item.category in CONTAINERS and all(hold.item is not item for hold in holds):
                    self._drink_unheld(body, item)
            self._use(body, holds)
        if self.paths.video:
            self._judge(body)
            self._as_taught(body)
        if self.paths.objects or self.paths.movement:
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
        *,
        wait: float = 0.0,
        pictures: bool | None = None,
        since: float | None = None,
        at: float | None = None,
        level: str | None = None,
        source: str = THINGS,
        category: str | None = None,
    ) -> Latch | None:
        """Follow whether something is going on: it counts once it lasted `dwell`, and ends once
        it hasn't been seen for `linger`. `on` is None when this frame can't tell, which ends it
        only after longer. `signs` makes the signs of it, given the latch.

        It isn't told before `wait` seconds have passed, though it may be over by then. `pictures`
        is what the video model says of what the rules found. What is only found out afterwards
        went on from `since` and was last seen `at`, and brings its own `level`."""
        key, clock = (kind, item), self._clock
        latch = body.latches.get(key)
        if on:
            if latch is None:
                began = clock if since is None else since
                latch = body.latches[key] = Latch(began, began)
            latch.last = max(latch.last, clock if at is None else at)
            latch.hand, latch.signs = hand, signs(latch) if signs else ()
        if latch is None:
            return None
        if pictures is not None:
            latch.pictures = pictures
        made = latch.signs
        if level is None and latch.pictures is not None:
            level = weighed(quality(made, faint), latch.pictures)
            source = f"{source}+{PICTURES}" if latch.pictures else source
            made = (*made, Sign(f"In the pictures it looks like {JUDGED[kind]}", latch.pictures))
        lasted = latch.last - latch.since >= dwell
        waiting = latch.doing is None and lasted and clock - latch.since < wait
        if latch.doing is not None and (on or pictures is False):  # also if that is what ends it
            doing = latch.doing
            doing.until, doing.signs, doing.hand = latch.last, made, latch.hand
            doing.level, doing.source = level, source
        elif latch.doing is None and lasted and not waiting and (on or wait):
            told = self._told_before(body, kind, item, latch)
            doing = self._begin(
                body, kind, item, latch.hand, latch.since, made, faint, latch, level, source,
                category,
            )  # fmt: skip
            if told is not None:  # the same, now known better
                doing.id = told.id
            if told is None or told.kind != kind:
                name = "drinking_started" if kind == DRINKING else "activity"
                self._note(
                    name, latch.since, latch.since, body, item, latch.hand, made, faint, doing
                )
        if not on and not waiting:
            allowed = linger if on is False else max(linger, 1.5)
            if clock - latch.last > allowed:
                self._finish(body.latches.pop(key), latch.last, body, item)
                return None
        return latch

    def _told_before(self, body: Body, kind: str, item: Item | None, latch: Latch) -> Doing | None:
        """What was already told of the same coming of a hand, before it was known what it did
        there or with what. It is one thing, so it is told on under the same id."""
        if kind not in JUDGED:
            return None
        for key, other in list(body.latches.items()):
            if other is latch or other.doing is None or key[0] not in JUDGED or key[1] is not None:
                continue
            del body.latches[key]
            latch.since = min(latch.since, other.since)
            latch.visit = latch.visit or other.visit
            return other.doing
        return None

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
        pictures = self._pictured(body, item)
        there = there and pictures is not False
        the = f"The {item.category}"

        def signs(latch):
            return (
                Sign(f"{the} came up to the mouth", True),
                Sign(f"{the} is at the mouth: {self._clock - latch.since:.1f} s so far", True),
                Sign("The hand that holds it is seen", False),
            )

        self._during(
            body, DRINKING, item, there, SIP_UNSEEN_HAND, LOWERED, None, signs, faint=True,
            pictures=pictures,
        )  # fmt: skip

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
        faint, pictures = hold.faint or unseen, self._pictured(body, item)
        if body.watched is not None and not pictures and quality(hold.signs, hold.faint) == WEAK:
            faint = True  # it may only stand behind that hand, and the pictures show no drink
        if faint and pictures is False:  # too little to stand up to that
            there = False
        self._during(
            body, DRINKING, item, there, dwell, LOWERED, hold.hand, signs, faint,
            pictures=pictures,
        )  # fmt: skip

    def _pictured(self, body: Body, item: Item) -> bool | None:
        """What the pictures say to somebody drinking from something. Eating looks too much like
        it to count against it. Once they agree, that stands for as long as it goes on."""
        if not self.paths.video:
            return None
        latch = body.latches.get((DRINKING, item))
        if latch is not None and latch.pictures or body.case.says(DRINKING, self._clock):
            return True
        return False if body.case.denies(DRINKING, self._clock) else None

    def _judge(self, body: Body) -> None:
        """Tell what movement and pictures come to, with whatever was seen in the hand. Each time
        a hand comes up is told once, as one thing, if broadly at first."""
        clock, case = self._clock, body.case
        going = next(
            (
                key
                for key, latch in body.latches.items()
                if key[0] in (*JUDGED, PHONE_AT_EAR) and latch.doing is not None
            ),
            None,
        )
        latch = body.latches.get(going)
        if latch is not None and (latch.last == clock or going[0] == PHONE_AT_EAR):
            now = case.at_mouth(clock)  # the rules over things tell what it does there
            if now is not None:
                latch.visit, now.told = now, True
            return
        judged = case.judge(clock)
        found = self._weigh(judged) if judged is not None else None
        visit = judged.visit if judged is not None else None
        if found is not None and latch is not None:
            (kind, thing), item = going, found[1]
            again = visit is not None and latch.visit not in (None, visit)
            if again and found[0] != kind:
                self._finish(body.latches.pop(going), latch.last, body, thing)
                latch = None
            elif not again and visit is not None and visit.over(clock):
                found = None
            elif found[0] == kind or found[0] == HAND_AT_MOUTH and kind in (DRINKING, EATING):
                if found[0] != kind or thing is not None and item is None:
                    was = latch.doing  # less is seen of it now, but enough to say it goes on
                    found = (kind, thing, was.quality, was.source, lambda latch: was.signs)
                else:
                    found = (kind, thing or item, *found[2:])
            elif kind != HAND_AT_MOUTH:
                found = None  # first one thing, then another: the first stands while it lasts
        if latch is None and visit is not None and visit.told:
            return
        if found is not None:
            kind, item, level, source, signs = found
            latch = self._during(
                body, kind, item, True, 0.0, LINGER, case.hands_there(clock), signs,
                since=judged.since, at=judged.at, level=level, source=source,
            )  # fmt: skip
            latch.visit = visit or latch.visit
            if visit is not None:
                visit.told = True
        elif latch is not None:
            left = latch.visit is not None and latch.visit.over(clock)
            linger = BETWEEN.get(going[0], LOWERED) if left else LINGER
            self._during(body, *going, False, 0.0, linger)

    def _weigh(self, judged: Judgement) -> tuple | None:
        """What a judgement comes to with what was seen in the hand: the activity, the thing it is
        done with, how well that is supported, from where, and the signs of it."""
        kind = HAND_AT_MOUTH if judged.kind == TO_MOUTH else judged.kind
        visit = judged.visit
        thing = visit.thing if visit is not None else None
        category = thing.category if thing is not None else None
        things = None
        if kind == COMBING:
            if category not in (None, "phone", "remote"):  # a brush is often taken for these
                return None
        elif category in CONTAINERS:
            broadly = kind == HAND_AT_MOUTH
            if visit.raised and (kind == EATING or broadly and visit.likeliest != DRINKING):
                kind = HAND_AT_MOUTH  # one says it is drunk, the other eaten or smoked
            elif visit.raised:
                kind, things = DRINKING, True
        elif category is not None:
            if kind == HAND_AT_MOUTH:
                return None
            things = False
        moves = backed(visit, kind) if self.paths.movement and visit is not None else None
        level = support(things, moves, True)
        if level is None:
            return None
        seen = ((THINGS, things), (MOVEMENT, moves), (PICTURES, True))
        source = "+".join(name for name, agrees in seen if agrees)

        def signs(latch):
            made = [Sign(f"In the pictures it looks like {JUDGED[kind]}", True)]
            place = "near the head" if kind == COMBING else "at the mouth"  # hair may be long
            if visit is None:
                made.append(Sign(f"A hand is {place}", None))
            else:
                lasted = f"{latch.last - latch.since:.1f} s so far"
                made.append(Sign(f"The {visit.side} hand is {place}: {lasted}", True))
                made.append(Sign("The elbow is bent", visit.bent))
                if self.paths.movement:
                    what = "combing hair" if kind == COMBING else "eating or drinking"
                    made.append(Sign(f"The arm moves as when {what}", moves is True))
            if category is not None:
                what = f"a {category}" + (", which speaks against it" if things is False else "")
                made.append(Sign(f"What is in the hand looks like {what}", things is not False))
                if things is None and category in CONTAINERS:
                    made.append(Sign(f"The {category} is at the mouth", visit.raised))
            elif self.paths.objects and visit is not None:
                made.append(Sign("What is in the hand is seen", None))
            return tuple(made)

        return kind, thing if things else None, level, source, signs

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
            # At the ear, or while the pictures show a brush, which is often taken for one
            at_ear = (PHONE_AT_EAR, item) in body.latches or (COMBING, None) in body.latches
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
        source = MOVEMENT if self.paths.movement else THINGS
        held = {hold.arm.side for hold in holds} | {s for h in holds if h.both for s in SIDES}
        busy = any(k[0] in (DRINKING, PHONE_AT_EAR, COMBING) for k in body.latches)
        mouth, nose = body.middle(MOUTH, clock), body.point(NOSE, clock)
        ears = [p for i in EARS if (p := body.point(i, clock)) is not None]
        shoulders = body.middle(tuple(SHOULDER.values()), clock)
        waving = at_face = at_head = to_mouth = at_ear = on_head = None
        turns, bare = 0, True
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
            to_it = np.inf
            if mouth is not None:
                to_it = np.hypot(*(hand - mouth)) / scale
                if empty and to_it <= 0.45:
                    to_mouth = side
                elif to_it >= NEAR:
                    arm.lowered = clock
            to_ear = min((np.hypot(*(hand - ear)) / scale for ear in ears), default=np.inf)
            if to_ear <= AT_EAR and to_ear < to_it:
                if np.mean([ear[1] for ear in ears]) - hand[1] > ABOVE_EARS * scale:
                    on_head = side
                else:
                    at_ear, bare = side, empty
            lately = [p for p in arm.trail if clock - p[0] <= 3.0]
            if len(lately) < 5:
                continue
            path = np.array([p[1:3] for p in lately])
            elbow = body.point(ELBOW[side], clock)
            recent = path[-_since(lately, clock - 2.0) :]
            wide, high = np.ptp(recent, axis=0)
            across = swings(recent[:, 0], WAVE * scale)
            if (
                shoulders is not None and elbow is not None and not face
                and (recent[:, 1] < shoulders[1]).mean() >= 0.8 and hand[1] < elbow[1]
                and wide > high and 3 <= across <= 12
                and not any(g and g[-1][1] <= TOUCH for g in arm.gaps.values())
            ):  # fmt: skip
                waving, turns = side, across
            head = to_nose <= 1.0 and hand[1] < nose[1] + 0.2 * scale
            axis = np.ptp(path, axis=0).argmax()
            near = np.hypot(*(path - nose).T) <= 1.1 * scale
            if head and near.mean() >= 0.9 and swings(path[:, axis], 0.12 * scale) >= 4:
                at_head, turns = side, swings(path[:, axis], 0.12 * scale)

        def told(*texts):
            return lambda latch: tuple(Sign(text, True) for text in texts)

        self._during(
            body, WAVING, None, waving is not None, 0.0, 1.0, waving,
            told(f"The {waving} hand is raised", f"It went from side to side {turns} times"),
            source=source,
        )  # fmt: skip
        self._during(
            body, AT_HEAD, None, at_head is not None and not busy, 0.0, 1.5, at_head,
            told(f"The {at_head} hand is at the head", f"It went to and fro {turns} times"),
            source=source,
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
            source=source,
        )  # fmt: skip
        wait = 0.0
        if self.paths.movement:
            by_ear = self._during(
                body, HAND_AT_EAR, None, at_ear is not None and not busy, EAR_SECONDS, 1.0, at_ear,
                lambda latch: (
                    Sign(f"The {at_ear} hand is at the ear: {clock - latch.since:.1f} s", True),
                    *((Sign("Nothing is seen in it", True),) if bare else ()),
                ),
                source=source,
            )  # fmt: skip
            on_top = self._during(
                body, HAND_ON_HEAD, None, on_head is not None and not busy, EAR_SECONDS, 1.0,
                on_head,
                lambda latch: (
                    Sign(f"The {on_head} hand is on the head: {clock - latch.since:.1f} s", True),
                    Sign("It is above the ears", True),
                ),
                source=source,
            )  # fmt: skip
            # The hand may have passed the face on its way: "touched their face" waits until it
            # is known whether it stays by the ear or on the head
            face = body.latches.get((HAND_AT_FACE, None))
            for there in (by_ear, on_top):
                if there is not None:
                    early = there.since - face.since if face is not None else 0.0
                    wait = max(wait, WAIT_BY_EAR + max(early, 0.0))
        if body.watched is not None:
            wait = max(wait, WAIT_FOR_PICTURES)
        if self.paths.bodies and any(  # what the hand is there for is told already
            key[0] in (*JUDGED, HAND_AT_EAR, HAND_ON_HEAD) and latch.doing is not None
            for key, latch in body.latches.items()
        ):
            body.latches.pop((HAND_AT_FACE, None), None)
            at_face = None
        self._during(
            body, HAND_AT_FACE, None, at_face is not None and not busy, 0.6, 0.6, at_face,
            told(f"The {at_face} hand is at the face", "Nothing is seen in it"),
            wait=wait, source=source,
        )  # fmt: skip

    def _as_taught(self, body: Body) -> None:
        """An activity taught at home, once most of the latest answers agree on it."""
        if self.taught is None:
            return
        lately = self._clock - (VOTES + 1) * VOTE_EVERY
        said = [(t, name) for t, name in body.votes if t >= lately]
        nothing = self.taught.background | {UNSURE}
        counted = Counter(name for _, name in said if name not in nothing)
        name, count = counted.most_common(1)[0] if counted else (None, 0)
        latch = body.latches.get((CUSTOM, None))
        if latch is not None and latch.doing is not None:
            going = latch.doing.category
            if name != going and count >= ENOUGH:
                self._finish(body.latches.pop((CUSTOM, None)), latch.last, body)
            else:
                name, count = going, ENOUGH if counted[going] >= STILL else 0
        since = min((t for t, told in said if told == name), default=self._clock)
        agreed = f"{counted[name]} of the last {len(said)} looks at pictures of them say so"
        self._during(
            body, CUSTOM, None, count >= ENOUGH, 0.0, 1.0, None,
            lambda latch: (Sign(agreed, True),),
            since=since, level=FAIR, source=PICTURES, category=name,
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
            if (
                left is None
                or item.category not in HANDLED
                or self._last_held.get(item, -1.0) >= left - 1
            ):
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
        self, body: Body, kind: str, item: Item | None, hand, since, signs, faint=False, latch=None,
        level=None, source=THINGS, category=None,
    ) -> Doing:  # fmt: skip
        if latch is None:
            latch = body.latches[(kind, item)] = Latch(since, self._clock)
        latch.doing = Doing(
            kind, body.track_id, body.segment_id, since, latch.last,
            item.id if item else None, item.category if item else category, hand, signs, faint,
            level=level, source=source,
        )  # fmt: skip
        return latch.doing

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
            if body is not None and doing.quality != WEAK and doing.kind not in PLAIN:
                body.done = doing
        if doing.kind == DRINKING and body is not None:
            seconds = doing.until - doing.since
            what = doing.category or "hand"
            if item is None:
                lowered = latch.visit is not None and latch.visit.left is not None
            signs = (
                *(s for s in doing.signs if "so far" not in s.text),
                Sign(f"The {what} was at the mouth for {seconds:.1f} s", True),
                Sign(f"The {what} was lowered again", True if lowered else None),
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
                item.category if item else doing.category if doing else None,
                hand,
                tuple(signs),
                faint,
                doing.id if doing else None,
                seconds,
                doing.level if doing else None,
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

    def last_done(self, track_id: int) -> Doing | None:
        """The last thing someone did that wasn't uncertain, once it is over."""
        body = self._bodies.get(track_id)
        return body.done if body is not None else None

    def diagnosis(self, track_id: int) -> dict:
        """What each path makes of someone by itself just now, and what it can't see."""
        body = self._bodies.get(track_id)
        if body is None:
            return {}
        clock, case = self._clock, body.case
        rules = next((d for d in self.doings(track_id) if THINGS in d.source.split("+")), None)
        answer = case.latest(clock)
        shares = {k: v for k, v in case.shares.items() if k != movement_model.OTHER}
        scores = {k: v for k, v in answer.scores.items() if k != OTHER} if answer else {}
        moves = max(shares, key=shares.get, default=None)
        looks = max(scores, key=scores.get, default=None)
        missing = []
        if body.middle(MOUTH, clock) is None:
            missing.append("The mouth can't be seen")
        unseen = [side for side in SIDES if body.palm(side, clock) is None]
        if unseen:
            missing.append(
                "Neither hand can be seen" if len(unseen) == 2
                else f"The {unseen[0]} hand can't be seen"
            )  # fmt: skip
        if self.paths.objects and all(self._in_hand(body, side) is None for side in SIDES):
            missing.append("Nothing is seen in a hand")
        if self.paths.video and body.watched is None:
            missing.append(
                "The video model isn't watching: it is somebody else's turn"
                if self.taught is not None
                else "The video model isn't watching: no hand is up"
            )
        return {
            "rules": rules and {
                "kind": rules.kind, "category": rules.category,
                "quality": quality(rules.signs, rules.faint),
            },
            "movement": moves and {
                "kind": moves, "share": round(shares[moves], 2),
                "hand": case.movement.hand, "seen": round(case.movement.seen, 2),
            },
            "video": looks and {
                "kind": looks, "share": round(scores[looks], 2),
                "sure": looks in SURE and bool(case.says(looks, clock)),
                "top": [[label, chance] for label, chance in answer.top],
                "age": round(clock - answer.at, 1), "seconds": round(answer.at - answer.began, 1),
            },
            "watching": body.watched is not None,
            "missing": missing,
        }  # fmt: skip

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

    def hands_at(self) -> list[dict]:
        """Where everybody's hands are in this frame, in pixels."""
        return [
            {
                "track_id": body.track_id,
                "hand": side,
                "at": [round(float(v), 1) for v in palm + self._camera],
                "scale": round(body.scale, 1),  # how many pixels a body scale is
            }
            for body in self._bodies.values()
            for side in SIDES
            if (palm := body.palm(side, self._clock, 0.0)) is not None
        ]

    def relationships(self) -> list[dict]:
        """Each person and thing with something between them now; no entry means nothing."""
        found = []
        if not self.paths.objects:
            return found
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
        if item.category in HANDLED:
            near = {
                side: gaps[-1][1]
                for side, arm in body.arms.items()
                if (gaps := arm.gaps.get(item)) and self._clock - gaps[-1][0] <= 0.6
            }
        else:  # nothing is told of hands on it, but where they are is
            near = {
                side: self._gap(palm, item, body.scale)
                for side in body.arms
                if (palm := body.palm(side, self._clock, 0.6)) is not None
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


def _hand_at(side: str, points: np.ndarray, scale: float) -> HandAt:
    """Where a hand is by the points of one pose, and which way its forearm goes."""
    seen = [i for i in HAND_POINTS[side] if points[i, 2] >= VISIBLE]
    elbow, wrist = points[ELBOW[side]], points[WRIST[side]]
    along = wrist[:2] - elbow[:2]
    length = float(np.hypot(*along))
    known = elbow[2] >= VISIBLE and length > 0.2 * scale
    return HandAt(side, points[seen, :2].mean(axis=0), scale, along / length if known else None)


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


def _widths(gap: float) -> str:
    return f"{gap:.1f} shoulder widths"


def _hand(side: str) -> str:
    return "hands" if side == BOTH else f"{side} hand"
