"""What someone is doing, when no one way of looking is enough.

Three paths watch the same person, and each fails in its own way:

- Things (`interactions`): a bottle in a hand and at the mouth says most. But a small thing is
  often hidden by the hand that holds it, or not found at all.
- Movement (`movement`, `movement_model`): body points show a hand going to the mouth whatever is
  in it. But not what for: people who eat, smoke, laugh and drink all do it.
- Pictures (`video_actions`): a video model sees the whole of it, bottle or not. But it was taught
  with films, and sees what it knows wherever it looks.

`Case` keeps what the last two make of one person, around each `Visit` of a hand to the mouth, and
`Case.judge` says what that comes to. Their scores are never averaged. Each path is one line of
evidence that speaks for something, against it, or not at all, and `support` counts them:

- Three that agree support it strongly. Two, with nothing against, make it possible. The pictures
  alone leave it uncertain. Anything less isn't told.
- What wasn't found isn't evidence against: a hand hides a bottle. What was seen to be otherwise
  is: with both hands in view and away from the head, nobody is drinking, whatever the pictures
  say. Nor is somebody whose hand is at the mouth while the pictures have found it nothing like
  drinking for a second (`UNLIKE`), whatever stands near that hand.
- Signs read from the same body points are one line, however many there are.
- The pictures have to agree with themselves, twice running, and must be of the time that a hand
  was there. Answers that come too late aren't used.
- Where it could be drinking, eating or smoking, it is told as what can be seen: a hand brought to
  the mouth.

`SURE` is what the video model's score has to reach. The numbers come from development clips of
films it wasn't taught with (PHASE_9D.md). Waving isn't among them, as clapping looks the same to
it, nor is anything it couldn't be tested on.
"""

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from .hands import SIDES
from .movement import Movement
from .movement_model import COMBING, HAND_TO_MOUTH
from .video_actions import FRAMES, Answer

DRINKING, EATING = "drinking", "eating"
SMOKING = "smoking"  # the model's answer; never told
STRONG, FAIR, WEAK = "strong", "fair", "weak"
THINGS, MOVEMENT, PICTURES = "rules", "movement", "video"  # where evidence came from, as kept

SURE = {DRINKING: 0.4, EATING: 0.5, COMBING: 0.6}
TO_MOUTH = (DRINKING, EATING, SMOKING)
SURE_TO_MOUTH = 0.6  # of these together
# The movement forest's share from which an arm counts as moving that way. Of the people combing
# their hair 89 in 100 reach it, and 41 of others with a hand there, so with less it isn't that. A
# hand that goes to the mouth isn't told apart as well, and with less there it says nothing
BACKED = {HAND_TO_MOUTH: 0.35, COMBING: 0.3}
AGREE = 2  # answers running that must say so
# A score that none of so many answers running came to, about a hand at the mouth: then it isn't
# that. It happens at some time to 13 in 100 of the hands of people who drink, and to 9 in 10 of all
# others
UNLIKE, HEARD = 0.15, 5
STALE = 1.5  # seconds after which an answer is too old to say what goes on
LATE = 2.5  # seconds after a hand left for which an answer may still be about it
BROADLY = 1.5  # seconds a hand has been there, or gone again, before it is told only broadly

AT_MOUTH = 1.0  # body scales from the mouth to the hand. A bottle is held well below it
GONE = 0.3  # further than that by this much, it has left
PAUSE = 0.6  # seconds it may be away for, and still be on the same visit
UNSEEN = 2.0  # or out of sight for
SHOWN = 0.4  # seconds of a visit that an answer has to have seen, and that combing takes
TWICE = 2  # frames a cup has to be seen at the mouth in: in one, food was taken for a glass
NEARER, AGAIN = 0.4, 1.6  # how much nearer than a second ago a hand has come up, and how often
NOTHING = 0.2  # below this for everything, what the video model has seen points to nothing
BENT = 110  # degrees at the elbow
SPAN = 5.0  # seconds of what the hands did that are kept


@dataclass(frozen=True)
class Paths:
    """Which ways of recognising are switched on. Things alone is Phase 9C."""

    objects: bool = True
    closer: bool = True  # a second look for things, near a hand
    movement: bool = True
    video: bool = True

    @property
    def bodies(self) -> bool:
        """Whether hands matter even where there is nothing to be seen in them."""
        return self.movement or self.video


@dataclass(eq=False)
class Visit:
    """A hand at the mouth, or at the hair round the face, from when it came until it left."""

    side: str
    since: float
    last: float
    came: bool  # it was seen coming, from well away
    bent: bool | None = None  # the elbow; None if it was never seen
    shares: dict[str, float] = field(default_factory=dict)  # the movement forest's highest
    things: Counter = field(default_factory=Counter)  # what was seen in the hand, how often
    at_lips: int = 0  # frames in which one of them, something to drink from, was at the mouth
    most: dict[str, float] = field(default_factory=dict)  # each kind's highest score about it
    lately: deque = field(default_factory=lambda: deque(maxlen=HEARD))  # all of its latest scores
    broadly: bool = False  # the pictures were sure it was to eat, drink or smoke, if not which
    left: float | None = None  # when it was first seen away again
    told: bool = False

    @property
    def thing(self) -> Any:
        """What was in the hand, going by most of the times that something was."""
        return next((thing for thing, _ in self.things.most_common(1)), None)

    @property
    def raised(self) -> bool:
        """Whether something to drink from was at the mouth, going by more than one glimpse."""
        return self.at_lips >= TWICE

    @property
    def likeliest(self) -> str:
        """Which of eating, drinking and smoking it looked most like to the video model."""
        return max(TO_MOUTH, key=lambda kind: self.most.get(kind, 0.0))

    def over(self, clock: float) -> bool:
        return clock - self.last > UNSEEN or self.left is not None and clock - self.left > PAUSE


@dataclass(frozen=True)
class Judgement:
    """Something that is probably going on, by the pictures and where the hands are."""

    kind: str
    visit: Visit | None  # None if it couldn't be seen where the hands were
    since: float
    at: float  # last seen to go on


@dataclass(eq=False)
class Case:
    """The evidence on one person. Begun again when it is no longer certain who they are."""

    visits: deque = field(default_factory=deque)
    seen: dict[str, deque] = field(default_factory=lambda: {side: deque() for side in SIDES})
    answers: deque = field(default_factory=lambda: deque(maxlen=AGREE))
    arrived: float = -math.inf  # when a hand last came up
    movement: Movement | None = None
    shares: dict[str, float] = field(default_factory=dict)  # of the movement forest

    def follow(
        self,
        clock: float,
        side: str,
        gap: float | None,
        bend: float | None = None,
        thing=None,
        raised: bool = False,
    ) -> None:
        """Where a hand is: body scales from the mouth, None if either wasn't seen; the angle at
        its elbow; what is seen in it; and whether that is something to drink from, at the mouth."""
        trail, visits = self.seen[side], self.visits
        trail.append((clock, gap))
        while trail[0][0] < clock - SPAN:
            trail.popleft()
        while visits and visits[0].last < clock - SPAN:
            visits.popleft()
        if gap is None:
            return
        visit = next((v for v in reversed(visits) if v.side == side), None)
        going = visit is not None and not visit.over(clock)
        if gap > AT_MOUTH + GONE:
            if going and visit.left is None:
                visit.left = clock
            return
        if not going:
            if gap > AT_MOUTH:
                return
            came = any(g is not None and g > AT_MOUTH + GONE for _, g in trail)
            visit = Visit(side, clock, clock, came)
            visits.append(visit)
            self.arrived = clock
        elif gap <= AT_MOUTH and clock - self.arrived >= AGAIN:
            before = max((g for t, g in trail if g is not None and t >= clock - 1.0), default=gap)
            self.arrived = clock if before - gap >= NEARER else self.arrived
        visit.last, visit.left = clock, None
        visit.at_lips += raised
        if thing is not None:
            visit.things[thing] += 1
        if bend is not None:
            visit.bent = bool(visit.bent) or bend <= BENT

    def moved(self, clock: float, movement: Movement | None, shares: dict[str, float]) -> None:
        """How they have been moving, and what the forest makes of that."""
        self.movement, self.shares = movement, shares
        for visit in self.visits:
            if clock - visit.last <= PAUSE:
                for kind in BACKED.keys() & shares.keys():
                    visit.shares[kind] = max(shares[kind], visit.shares.get(kind, 0.0))

    def saw(self, answer: Answer | None) -> None:
        """What the video model makes of them now."""
        if answer is None or self.answers and answer.at <= self.answers[-1].at:
            return
        self.answers.append(answer)
        for visit in self.visits:
            if visit.since + SHOWN <= answer.at and answer.began <= visit.last:
                visit.lately.append(answer.scores)
                for kind, score in answer.scores.items():
                    visit.most[kind] = max(score, visit.most.get(kind, 0.0))

    def latest(self, clock: float) -> Answer | None:
        """Its latest answer, unless that is too old to say what goes on."""
        if not self.answers or clock - self.answers[-1].at > STALE:
            return None
        return self.answers[-1]

    def says(self, kind: str, clock: float) -> bool | None:
        """Whether the video model is sure of something. None if it has nothing to say."""
        if self.latest(clock) is None or len(self.answers) < AGREE:
            return None
        if kind == HAND_TO_MOUTH:
            return all(
                sum(a.scores.get(k, 0.0) for k in TO_MOUTH) >= SURE_TO_MOUTH for a in self.answers
            )
        return all(a.scores.get(kind, 0.0) >= SURE[kind] for a in self.answers)

    def lost_on(self, clock: float) -> bool:
        """Whether a hand has just come up to somebody the video model has long been watching for
        nothing. All it makes one thing of was before, and a sip would be over before it counted
        for much in that."""
        answer = self.latest(clock)
        return (
            self.arrived == clock
            and answer is not None
            and answer.frames >= FRAMES
            and max(answer.scores.get(kind, 0.0) for kind in {*SURE, *TO_MOUTH}) < NOTHING
        )

    def denies(self, kind: str, clock: float) -> bool:
        """Whether it has seen a hand at the mouth for a while, and nothing like that lately."""
        visit = self.at_mouth(clock)
        return visit is not None and self.latest(clock) is not None and unlike(visit, kind)

    def judge(self, clock: float) -> Judgement | None:
        """What is going on by the pictures and the hands, or was until a moment ago."""
        answer = self.latest(clock)
        if answer is None:
            return None
        for kind in sorted(SURE, key=lambda k: -answer.scores.get(k, 0.0)):
            if not self.says(kind, clock):
                continue
            visit = self._shown(answer, clock)
            if kind == COMBING and (
                visit is None or visit.over(clock) or visit.last - visit.since < SHOWN
            ):
                continue  # that lasts: the hand has to be there still, and for more than a glimpse
            if visit is not None:
                return Judgement(kind, visit, visit.since, visit.last)
            if not self.elsewhere(answer.began, answer.at):  # when it began isn't known
                return Judgement(kind, None, self.answers[0].at, answer.at)
        now = self._shown(answer, clock)
        if now is not None and self.says(HAND_TO_MOUTH, clock):
            now.broadly = True
            if now.told:
                return Judgement(HAND_TO_MOUTH, now, now.since, now.last)
        for visit in self.visits:  # by now it should have become clear which it is
            since = visit.last if visit.over(clock) else visit.since
            if visit.broadly and not visit.told and BROADLY <= clock - since:
                return Judgement(HAND_TO_MOUTH, visit, visit.since, visit.last)
        return None

    def at_mouth(self, clock: float) -> Visit | None:
        """A hand that is at the mouth now."""
        going = [v for v in self.visits if not v.over(clock)]
        return max(going, key=lambda v: v.last, default=None)

    def hands_there(self, clock: float) -> str | None:
        """Which hands are at the mouth now."""
        going = {v.side for v in self.visits if not v.over(clock)}
        return "both" if len(going) == 2 else next(iter(going), None)

    def _shown(self, answer: Answer, clock: float) -> Visit | None:
        """The visit that an answer is about: the latest it saw enough of, but one that was told
        already for as long as that is in it."""
        found = None
        for visit in self.visits:
            if visit.last < answer.began or clock - visit.last > LATE:
                continue
            if answer.at - visit.since >= SHOWN:
                if visit.told:
                    return visit
                found = visit
        return found

    def elsewhere(self, since: float, until: float) -> bool:
        """Whether both hands were in view for most of that time, which none spent at the head."""
        for trail in self.seen.values():
            gaps = [gap for t, gap in trail if since <= t <= until]
            if not gaps or sum(gap is not None for gap in gaps) < 0.6 * len(gaps):
                return False
        return True


def backed(visit: Visit, kind: str) -> bool | None:
    """Whether the arm moved as it does for something, going by the movement forest. None if it
    can't tell."""
    kind = COMBING if kind == COMBING else HAND_TO_MOUTH
    if kind not in visit.shares:
        return None
    if visit.shares[kind] >= BACKED[kind]:
        return True
    return False if kind == COMBING else None


def unlike(visit: Visit, kind: str) -> bool:
    """Whether the video model has been saying for a while that it isn't that. What it said when the
    hand came up doesn't count for ever: a hand may stay there for a minute."""
    return len(visit.lately) == HEARD and all(s.get(kind, 0.0) < UNLIKE for s in visit.lately)


def support(things: bool | None, movement: bool | None, pictures: bool | None) -> str | None:
    """How well three independent kinds of evidence support something together: for it (True),
    against it (False), or nothing to say (None). None if that isn't enough to tell it."""
    found = (things, movement, pictures)
    agree, against = found.count(True), found.count(False)
    if agree == 3:
        return STRONG
    if agree == 2:
        return WEAK if against else FAIR
    if pictures and not against:
        return WEAK
    return None


def weighed(quality: str, pictures: bool | None) -> str:
    """What the rules over things found, once the pictures have been heard on it."""
    ladder = (WEAK, FAIR, STRONG)
    step = {True: 1, False: -1, None: 0}[pictures]
    return ladder[max(0, min(len(ladder) - 1, ladder.index(quality) + step))]
