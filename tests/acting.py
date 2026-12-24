"""Made-up people using made-up things, for testing interactions without models or footage.

A `Person` is a body facing the camera whose hands go where a script says; a thing is a box, a
name and a confidence. `Stage` plays both to `Interactions`, frame by frame. `Pictures` and
`Moves` stand in for the video model and the movement forest, and say what a test has them say.
"""

import zlib

import numpy as np

from cvpipeline.interactions import Interactions, Seen
from cvpipeline.pose import Pose
from cvpipeline.scene import Detection
from cvpipeline.video_actions import FRAMES, LEAST, OTHER, Answer

WIDTH, HEIGHT = 960, 540
SCALE = 91  # pixels: the body scale of the person drawn here
IMAGE = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
# From the middle of the shoulders
MOUTH, LAP = (0, -40), {"left": (45, 120), "right": (-45, 120)}
LABELS = {"phone": "cell phone", "sofa": "couch", "table": "dining table"}


def path(t, *stops):
    """Where something is at `t` that goes straight from stop to stop: (seconds, (x, y))."""
    times = [s[0] for s in stops]
    return tuple(float(np.interp(t, times, [s[1][axis] for s in stops])) for axis in (0, 1))


def thing(name, centre, size=(24, 60), confidence=0.8):
    x, y = centre
    w, h = size
    box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    return Detection(0, LABELS.get(name, name), box, confidence)


class Person:
    """Someone sitting, or `standing`, with the middle of their shoulders at `at`. Hands are
    places in the picture, or None for one that can't be seen; by default they lie in the lap."""

    def __init__(self, at=(480, 200), left="lap", right="lap", track_id=1, segment="s1", **more):
        self.at = np.array(at, float)
        self.track_id, self.segment = track_id, segment
        self.hands = {
            side: tuple(self.at + LAP[side]) if isinstance(hand, str) else hand
            for side, hand in (("left", left), ("right", right))
        }
        self.standing = more.get("standing", False)
        self.walking = more.get("walking", False)
        self.hidden = more.get("hidden", ())  # points that can't be seen
        self.look = more.get("look")  # where the nose points, from the ears
        self.fresh = more.get("fresh", True)
        self.since = more.get("since", 0.0)  # when the segment began

    @property
    def box(self):
        x, y = self.at
        return (x - 80, y - 90, x + 80, y + (375 if self.standing else 315))

    def pose(self, t):
        points = np.zeros((33, 3))

        def put(index, x, y):
            points[index] = (*(self.at + (x, y)), 0.95)

        put(0, 0, -52)
        for side, ears, mouth, shoulder, hip in ((1, 7, 9, 11, 23), (-1, 8, 10, 12, 24)):
            put(ears, 20 * side, -54)  # the person's left is on the picture's right
            put(mouth, 7 * side, MOUTH[1])
            put(shoulder, 40 * side, 0)
            put(hip, 30 * side, 140)
            put(hip + 2, 32 * side, 252 if self.standing else 200)  # knees
            put(hip + 4, 32 * side, 359 if self.standing else 300)  # ankles
        if self.look is not None:
            points[0, :2] += self.look
        for side, sign, (elbow, wrist, *rest) in (
            ("left", 1, (13, 15, 17, 19)),
            ("right", -1, (14, 16, 18, 20)),
        ):
            hand = self.hands[side]
            if hand is None:
                continue
            shoulder = self.at + (40 * sign, 0)
            middle = (shoulder + hand) / 2
            reach = np.hypot(*(np.array(hand) - shoulder))
            out = np.sqrt(max(85**2 - (reach / 2) ** 2, 0))  # an arm of two parts of 85 pixels
            points[elbow] = (middle[0] + sign * out * 0.6, middle[1] + out * 0.8, 0.95)
            for index in (wrist, *rest):
                points[index] = (*hand, 0.95)
        points[list(self.hidden), 2] = 0.1
        return Pose(points, t)

    def seen(self, t):
        return Seen(
            self.track_id,
            self.segment,
            self.since,
            self.box,
            self.pose(t),
            self.fresh,
            self.walking,
        )


class Pictures:
    """Says `says`, or `says(who, t)`, of anybody it was shown for long enough: scores by kind. Its
    600 answers themselves are `seen`, or `seen(who, t)`."""

    problem, loaded, took = None, True, 8.5

    def __init__(self, says, seen=None):
        self.says, self.seen = says, np.zeros(600) if seen is None else seen
        self.shown = {}  # when the pictures of each were taken
        self.forgot = []

    def show(self, who, at, image):
        self.shown.setdefault(who, []).append(at)

    def answer(self, who):
        times = self.shown.get(who, [])[-FRAMES:]
        if len(times) < LEAST:
            return None
        scores = self.says(who, times[-1]) if callable(self.says) else self.says
        scores = {**scores, OTHER: 1 - sum(scores.values())}
        seen = self.seen(who, times[-1]) if callable(self.seen) else self.seen
        return Answer(times[0], times[-1], len(times), scores, (("a class", 0.5),), seen)

    def forget(self, who):
        self.shown.pop(who, None)
        self.forgot.append(who)


def answered(what, seed=0, moments=10):
    """What the video model might answer, `moments` times, while somebody does `what`: each kind
    of thing in its own corner of its 600 answers, a little different each time."""
    centre = np.random.default_rng(zlib.crc32(what.encode())).normal(size=600)
    found = 2 * centre + np.random.default_rng(seed).normal(size=(moments, 600))
    return found - found.mean(axis=1, keepdims=True)


class Moves:
    """Gives every movement the same shares, and none of what isn't named."""

    def __init__(self, **shares):
        self.given = {"hand_to_mouth": 0.0, "combing_hair": 0.0, "waving": 0.0, **shares}
        self.given["other"] = 1 - sum(self.given.values())

    def shares(self, movement):
        return self.given


class Stage:
    def __init__(self, hands=None, **more):
        self.told = Interactions(hands, **more)
        self.notes = []
        self.ended = []
        self.now = 0.0
        self.relations = []  # (seconds, person, thing, relation)

    def play(self, seconds, people, things, fps=12, camera=lambda t: (0, 0), image=IMAGE):
        """`people(t)` and `things(t)` say who and what is there, `t` seconds into the whole
        play. `things(t)` is None for a frame the detector doesn't look at."""
        end = self.now + seconds
        while self.now < end - 1e-9:
            t = self.now
            there = people(t)
            there = there if isinstance(there, list | tuple) else [there]
            shown = image(t) if callable(image) else image
            found = things(t)
            self.notes += self.told.update(t, found, [p.seen(t) for p in there], shown, camera(t))
            self.ended += self.told.take_ended()
            self.relations += [
                (t, r["track_id"], r["object"], r["relation"]) for r in self.told.relationships()
            ]
            self.now = t + 1 / (fps(t) if callable(fps) else fps)
        return self

    def stop(self):
        self.told.interrupt()
        self.ended += self.told.take_ended()
        return self

    @property
    def kinds(self):
        """What was told, leaving out things merely turning up."""
        return [n.kind for n in self.notes if n.kind != "object_observed"]

    def note(self, kind):
        found = [n for n in self.notes if n.kind == kind]
        assert len(found) == 1, f"{kind}: {[(n.kind, round(n.at, 2)) for n in self.notes]}"
        return found[0]

    def done(self, kind):
        return [d for d in self.ended if d.kind == kind]

    def item(self, item_id):
        return next(i for i in self.told.items.confirmed() if i.id == item_id)
