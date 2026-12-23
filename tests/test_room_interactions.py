"""What a room keeps and shows of people using things, from made-up people and boxes."""

import json

import numpy as np
import pytest
from acting import IMAGE, WIDTH, Person, path, thing
from test_interactions import LAP, TABLE, drink, grip, hold_without_drinking

from cvpipeline import room as rooms
from cvpipeline.faces import Face
from cvpipeline.interactions import Interactions
from cvpipeline.room import Action, Event, Room, Segment
from cvpipeline.scene import Detection, Observation

RAHUL = 1  # an enrolled person's id
FACES = {RAHUL: np.eye(16, dtype=np.float32)[RAHUL]}


@pytest.fixture(autouse=True)
def rules_alone(monkeypatch):
    monkeypatch.setattr(rooms, "POSTURE_MODEL", None)


class Play:
    """People and things, scripted by time, watched by a Room."""

    def __init__(self, named=False, interactions=True):
        self.people = []
        self.gallery = {person: face[None] for person, face in FACES.items()}
        faces = self if named else None
        engine = Interactions() if interactions else None
        self.room = Room("session", self, faces, lambda: self.gallery, interactions=engine)
        self.records, self.views, self.now = [], {}, 0.0

    # Stands in for the pose and the face readers: both see whom the script puts there

    def estimate(self, image, key, box, time_ms, others=()):
        middle = (box[0] + box[2]) / 2
        person = min(self.people, key=lambda p: abs(p.at[0] - middle))
        return person.pose(time_ms / 1000)

    def release(self, key):
        pass

    def find(self, image):
        return [
            Face(np.array([p.at[0] - 30, p.at[1] - 85, 60, 60], np.float32), np.array([RAHUL]))
            for p in self.people
        ]

    def find_in(self, image, box, least):
        return self.find(image)

    def embed(self, image, face):
        return FACES[int(face.raw[0])]

    def face_in(self, image, box):
        return 0.9

    def play(self, until, people, things, fps=12):
        while self.now < until - 1e-9:
            t = self.now
            there = people(t)
            self.people = there if isinstance(there, list) else [there]
            found = things(t)
            self.keep(
                self.room.observe(
                    Observation(
                        "room", 0, round(t * 1000), "video", WIDTH, IMAGE.shape[0],
                        [Detection(0, "person", p.box, 0.9) for p in self.people],
                        found or [], [], 1.0, None, detector_ran=found is not None,
                    ),
                    IMAGE,
                )
            )  # fmt: skip
            self.now = t + 1 / fps
        return self

    def keep(self, update):
        self.records += update.records
        if update.view:
            self.view = self.views[round(self.now, 2)] = json.loads(json.dumps(update.view))
        return self

    def events(self, *kinds):
        found = [r for r in self.records if isinstance(r, Event) and (not kinds or r.kind in kinds)]
        return sorted(found, key=lambda e: e.at)

    def actions(self):
        """What a store would hold: the last of each."""
        return {r.id: r for r in self.records if isinstance(r, Action)}.values()


def whole_scene(t):
    """Comes in from the left, sits, takes the bottle, drinks, puts it back, stands and leaves."""
    if t < 3:
        return [Person(path(t, (0, (90, 150)), (3, (480, 150))), standing=True)]
    if t < 5:
        return [Person((480, 150), standing=True)]
    if t < 18:
        return [Person((480, 200), left=drink(t - 7)[0])]
    if t < 20:
        return [Person((480, 150), standing=True)]
    if t < 23:
        return [Person(path(t, (20, (480, 150)), (23, (60, 150))), standing=True)]
    return []


def whole_table(t):
    return [thing("bottle", drink(t - 7)[1] if t < 18 else grip(TABLE))]


def test_the_whole_scene():
    play = Play(named=True).play(30, whole_scene, whole_table)
    play.keep(play.room.close())
    kinds = [
        (e.detail or {}).get("to", e.kind) if e.kind == "posture_changed" else e.kind
        for e in play.events()
    ]
    order = [
        "person_observed", "walking", "sitting", "reached", "picked_up", "drinking_started",
        "drinking_finished", "placed_down", "standing", "person_left",
    ]  # fmt: skip
    told = [k for k in kinds if k in order]
    # "standing" also comes between walking in and sitting down
    first_stand = told.index("standing")
    assert first_stand < told.index("sitting")
    last = len(told) - 1 - told[::-1].index("standing")
    story = [k for i, k in enumerate(told) if k not in ("walking", "standing") or i == last]
    assert story == [k for k in order if k != "walking"]
    assert "walking" in told
    # Everything done with the bottle is told of one person and one thing
    done = play.events("reached", "picked_up", "drinking_started", "placed_down")
    assert {(e.track_id, e.detail["object"]) for e in done} == {(1, "bottle_01")}
    actions = {a.kind: a for a in play.actions()}
    assert set(actions) == {"holding", "drinking"}
    drinking = actions["drinking"]
    assert drinking.ended_at - drinking.started_at == pytest.approx(2200, abs=500)
    segments = {r.id: r for r in play.records if isinstance(r, Segment)}
    assert segments[drinking.segment_id].person_id == RAHUL


def test_posture_action_and_thing_are_told_apart():
    play = Play().play(12, lambda t: Person(left=drink(t - 6)[0]), lambda t: [
        thing("bottle", drink(t - 6)[1])])  # fmt: skip
    (track,) = play.view["tracks"]
    assert track["posture"]["state"] == "sitting"
    assert [a["kind"] for a in track["actions"]] == ["drinking", "holding"]
    drinking = track["actions"][0]
    assert (drinking["object"], drinking["hand"], drinking["quality"]) == (
        "bottle_01", "left", "strong",
    )  # fmt: skip
    assert ["The bottle was raised to the mouth", True] in drinking["signs"]
    (bottle,) = play.view["object_tracks"]
    assert (bottle["id"], bottle["held_by"], bottle["hand"]) == ("bottle_01", 1, "left")
    assert bottle["observed"] and bottle["age"] == 0
    (relation,) = play.view["relationships"]
    assert (relation["track_id"], relation["object"], relation["relation"]) == (
        1, "bottle_01", "near_mouth",
    )  # fmt: skip


def test_without_interactions_nothing_changes():
    play = Play(interactions=False).play(
        10, lambda t: Person(left=drink(t)[0]), lambda t: [thing("bottle", drink(t)[1])]
    )
    assert list(play.actions()) == []
    assert "object_tracks" not in play.view and "actions" not in play.view["tracks"][0]
    assert {e.kind for e in play.events()} <= {
        "monitoring_started", "person_observed", "room_occupied", "posture_changed",
    }  # fmt: skip


def test_what_the_detector_found_earlier_is_not_seen_again():
    """A skipped frame still carries the last boxes: they are shown, and are evidence of nothing."""
    play = Play().play(3, lambda t: Person(), lambda t: [thing("bottle", TABLE)])
    seen = play.view["object_tracks"][0]["last_seen"]
    play.play(4, lambda t: Person(), lambda t: None)
    (bottle,) = play.view["object_tracks"]
    assert not bottle["observed"] and bottle["last_seen"] == seen
    assert bottle["age"] == pytest.approx(1, abs=0.2)


def test_an_action_going_on_is_saved_as_it_goes():
    play = Play().play(25, lambda t: Person(left=hold_without_drinking(t)[0]), lambda t: [
        thing("bottle", hold_without_drinking(t)[1])])  # fmt: skip
    (holding,) = play.actions()  # not over yet, but a crash now would lose at most ten seconds
    assert 25_000 - holding.ended_at <= 10_500


def test_a_lost_camera_ends_what_was_going_on():
    def person(t):
        return Person(left=hold_without_drinking(t)[0] if t < 20 else LAP)

    def things(t):
        return [thing("bottle", hold_without_drinking(t)[1] if t < 20 else grip(TABLE))]

    play = Play().play(8, person, things)
    play.keep(play.room.camera("disconnected"))
    (holding,) = play.actions()
    assert holding.ended_at <= 8000
    play.keep(play.room.camera("active"))
    play.now = 20.0
    play.play(24, person, things)
    assert len(play.actions()) == 1
    assert not play.events("placed_down", "released")


def test_what_a_forgotten_person_does_is_no_longer_theirs():
    play = Play(named=True).play(8, lambda t: Person(left=hold_without_drinking(t)[0]), lambda t: [
        thing("bottle", hold_without_drinking(t)[1])])  # fmt: skip
    before = {a.id for a in play.actions()}
    play.gallery = {}
    play.keep(play.room.forget_person(RAHUL))
    play.play(10, lambda t: Person(left=hold_without_drinking(8)[0]), lambda t: [
        thing("bottle", hold_without_drinking(8)[1])])  # fmt: skip
    segment = play.room.people[1].segment
    assert segment.person_id is None
    now = play.view["tracks"][0]["actions"][0]
    assert now["id"] not in before
    kept = [a for a in play.actions() if a.id == now["id"]]
    assert all(a.segment_id == segment.id for a in kept)
