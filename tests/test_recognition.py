"""Phase 9D.1: more kinds of things, looked at closer where that helps, and what must not follow
from it. People, boxes and the detector's answers are made up: nothing here says how well things
are recognised in real video."""

import json

import numpy as np
import pytest
from acting import SCALE, Person, Stage, path, thing
from test_interactions import AT_MOUTH, LAP, TABLE, Fingers, drink, one
from test_multimodal import LIPS, Closer
from test_room_interactions import Play

from cvpipeline import kinds
from cvpipeline.closer import Look
from cvpipeline.fusion import Paths
from cvpipeline.interactions import Interactions
from cvpipeline.kinds import KINDS, TRACKED
from cvpipeline.scene import OPERATING, WEAK_OBJECT, Detection

THINGS = Paths(movement=False, video=False)
AT_FACE = {"hand_at_face"}  # true whatever the hand has, and all that is said then
DOWN = (3, 22)  # looking down at what is in the hands
CHEST = (520, 290)


# The one list of kinds


def test_what_goes_for_a_kind_is_said_once():
    names = [kind.name for kind in KINDS.values()]
    assert len(names) == len(set(names)) == len(TRACKED)
    assert all(kinds.KINDS[name].name == name for name in TRACKED.values())
    # What an action may be told of is carried, and so is all that hands may hold
    assert kinds.HANDLED <= kinds.PORTABLE and kinds.HANDHELD <= kinds.PORTABLE
    assert kinds.CONTAINERS == {"bottle", "cup", "glass"}
    assert {"chair", "sofa", "table", "bed"}.isdisjoint(kinds.PORTABLE)
    # These are seen and followed, and nothing is told of hands on them
    followed_only = {"mouse", "keyboard", "clock", "scissors", "toothbrush", "spoon", "fork"}
    assert followed_only <= kinds.PORTABLE - kinds.HANDLED


def test_kinds_that_look_alike_are_not_the_same_kind():
    assert kinds.close("phone", "mouse") and kinds.close("book", "keyboard")
    assert kinds.close("handbag", "backpack") and kinds.close("cup", "glass")
    assert not kinds.close("phone", "cup") and kinds.alike("phone", "cup")
    assert not kinds.alike("phone", "book") and not kinds.alike("mouse", "clock")


def test_what_is_asked_of_people_is_what_it_was():
    """Only things were given their own limits."""
    assert OPERATING["dfine_n"] == (0.55, 0.25) and WEAK_OBJECT == 0.2


# What must not follow from seeing more


@pytest.mark.parametrize("name", ["mouse", "clock", "keyboard", "remote"])
def test_only_a_phone_is_a_phone_in_use(name):
    stage = Stage(Fingers()).play(
        8, lambda t: Person(left=CHEST, look=DOWN), lambda t: [thing(name, CHEST, (40, 50))]
    )
    assert not {"using_phone", "phone_at_ear", "reading"} & set(stage.kinds)
    ear = (512, 152)
    at_ear = Stage().play(6, one(lambda t: ear), lambda t: [thing(name, ear, (22, 40))])
    assert not {"using_phone", "phone_at_ear"} & set(at_ear.kinds)


@pytest.mark.parametrize("name", ["mouse", "keyboard", "clock", "toothbrush", "scissors"])
def test_hands_on_what_is_only_followed_are_not_told(name):
    """At a desk a hand is on the mouse all day."""

    def things(t):
        hand, centre = drink(t)
        return [thing(name, centre, (40, 45))]

    stage = Stage().play(11, one(lambda t: drink(t)[0]), things)
    assert set(stage.kinds) == AT_FACE and stage.item(f"{name}_01").observed
    assert stage.done("holding") == []


def test_a_keyboard_called_a_book_now_and_then_is_not_read():
    def things(t):
        name = "book" if int(t * 12) % 4 == 0 else "keyboard"
        return [thing(name, (500, 320), (160, 60), 0.7)]

    stage = Stage().play(12, lambda t: Person(left=(520, 310), right=(470, 310), look=DOWN), things)
    assert "reading" not in stage.kinds
    assert [i.category for i in stage.told.items.confirmed()] == ["keyboard"]


def test_a_cup_in_the_background_is_not_drunk_from():
    """The hand is at the mouth, and the cup on a shelf."""
    shelf = (800, 120)
    stage = Stage().play(10, one(lambda t: AT_MOUTH), lambda t: [thing("cup", shelf, (40, 45))])
    assert set(stage.kinds) == AT_FACE and stage.item("cup_01").state == "stationary"


def test_a_remote_on_the_desk_is_not_held():
    """A hand lies beside it."""
    stage = Stage().play(
        10, one(lambda t: (590, 330)), lambda t: [thing("remote", (640, 330), (24, 60))]
    )
    assert not {"holding", "picked_up", "reached"} & set(stage.kinds)
    assert {r[3] for r in stage.relations} <= {"near", "near_hand", "unknown"}


def test_a_hand_at_the_hair_with_nothing_in_it_is_not_said_to_comb():
    hair = (500, 120)
    stage = Stage(paths=THINGS, closer=Closer(lambda hand: [])).play(
        8, one(lambda t: hair), lambda t: []
    )
    assert "combing_hair" not in stage.kinds and "holding" not in stage.kinds


def test_a_weak_box_in_a_hand_starts_no_action():
    """Something like a phone at the ear, never surely one."""
    ear = (512, 152)
    closer = Closer(lambda hand: [])
    found = lambda t: [thing("phone", ear, (22, 40), 0.35)]  # noqa: E731
    stage = Stage(paths=THINGS, closer=closer).play(8, one(lambda t: ear), found)
    assert set(stage.kinds) == AT_FACE and stage.told.items.confirmed() == []


def test_when_a_phone_turns_out_to_be_a_mouse_what_was_told_of_it_ends():
    def things(t):
        return [thing("phone" if t < 5 else "mouse", CHEST, (40, 50), 0.7)]

    # It was called a phone for five seconds, so it takes longer than that to be sure it isn't
    stage = Stage(Fingers()).play(16, lambda t: Person(left=CHEST, look=DOWN), things)
    [used] = stage.done("using_phone")
    assert used.category == "phone" and 10 < used.until < 14
    [now] = stage.told.items.confirmed()
    assert now.category == "mouse" and stage.told.holder(now) is None


def test_one_thing_after_another_in_the_same_hand():
    """A cup is put down and a phone taken: two things, told apart."""
    put, take = (560, 330), (400, 330)

    def hand(t):
        return path(t, (0, put), (1, put), (1.5, CHEST), (4, CHEST), (4.5, put), (5, put),
                    (5.8, take), (6.2, take), (6.8, CHEST), (12, CHEST))  # fmt: skip

    def things(t):
        cup = thing("cup", hand(t) if 1 <= t <= 4.8 else put, (40, 45))
        phone = thing("phone", hand(t) if t >= 6.2 else take, (30, 50))
        return [cup, phone]

    stage = Stage().play(11, one(hand), things)
    items = {i.id: i for i in stage.told.items.confirmed()}
    assert items.keys() == {"cup_01", "phone_01"}
    assert all(i.stability == 1 for i in items.values())
    assert stage.told.holder(items["cup_01"]) is None
    assert stage.told.holder(items["phone_01"]) is not None


# When to look closer


class Watcher(Closer):
    """Notes when it was asked, for how many hands, and at what."""

    def __init__(self, there=lambda hand: [], at=None):
        super().__init__(there)
        self.asked, self.seen_there = [], at

    def by_hand(self, image, hands, turn=0, known=()):
        self.asked.append(("hand", tuple(h.side for h in hands), turn))
        return super().by_hand(image, hands, turn, known)

    def at(self, image, box, hands=(), known=()):
        self.asked.append(("candidate", tuple(round(v) for v in box), None))
        if self.seen_there is None:
            return None
        return Look((0, 0, 960, 540), "hand", found=self.seen_there(box))

    @staticmethod
    def shows_more(shape, box):
        return True


def test_a_hand_held_up_still_is_looked_at_though_it_does_not_move():
    """Showing something to the camera."""
    up = (560, 240)
    watcher = Watcher()
    Stage(paths=THINGS, closer=watcher).play(3, one(lambda t: up), lambda t: [])
    assert watcher.asked and {what for what, *_ in watcher.asked} == {"hand"}
    # Squares of another size each time, and further apart
    assert [turn for *_, turn in watcher.asked] == list(range(len(watcher.asked)))
    assert len(watcher.asked) <= 4


def test_both_hands_on_one_thing_are_one_look():
    watcher = Watcher()
    both = lambda t: Person(left=(520, 260), right=(440, 260))  # noqa: E731
    Stage(paths=THINGS, closer=watcher).play(2, both, lambda t: [])
    assert watcher.asked and all(set(sides) == {"left", "right"} for _, sides, _ in watcher.asked)
    apart = Watcher()
    wide = lambda t: Person(left=(640, 200), right=(320, 200))  # noqa: E731
    Stage(paths=THINGS, closer=apart).play(2, wide, lambda t: [])
    assert {sides for _, sides, _ in apart.asked} == {("left",), ("right",)}


def test_something_unsure_is_looked_at_with_nobody_there():
    box = lambda t: [thing("mouse", (300, 300), (50, 30), 0.33)]  # noqa: E731
    watcher = Watcher(at=lambda box: [Detection(0, "mouse", box, 0.7)])
    stage = Stage(paths=THINGS, closer=watcher).play(3, lambda t: [], box)
    assert [i.id for i in stage.told.items.confirmed()] == ["mouse_01"]
    before = len(watcher.asked)
    stage.play(20, lambda t: [], box)
    assert len(watcher.asked) - before <= 4  # once it is known there is little to look for


def test_what_stays_unsure_is_looked_at_ever_more_seldom():
    watcher = Watcher(at=lambda box: [])
    stage = Stage(paths=THINGS, closer=watcher).play(
        40, lambda t: [], lambda t: [thing("phone", (300, 300), (50, 60), 0.35)]
    )
    assert stage.told.items.confirmed() == [] and 3 <= len(watcher.asked) <= 7


def test_nothing_is_looked_at_while_all_is_known():
    cup = lambda t: [thing("cup", (CHEST[0], CHEST[1] - 5), (40, 45), 0.9)]  # noqa: E731
    watcher = Watcher()
    stage = Stage(paths=THINGS, closer=watcher).play(2, one(lambda t: CHEST), cup)
    watcher.asked.clear()
    stage.play(6, one(lambda t: CHEST), cup)
    assert watcher.asked == []


def test_a_look_is_made_when_somebody_asks():
    watcher = Watcher()
    stage = Stage(paths=THINGS, closer=watcher).play(4, one(lambda t: LAP), lambda t: [])
    assert watcher.asked == []  # the hands lie in the lap
    stage.told.look_now()
    stage.play(1, one(lambda t: LAP), lambda t: [])
    assert watcher.asked and stage.told.items.candidates == []
    asked = len(watcher.asked)
    assert stage.play(8, one(lambda t: LAP), lambda t: []) and len(watcher.asked) <= asked + 3


def test_a_slow_look_leaves_time_for_everything_else():
    class Slow(Watcher):
        def by_hand(self, *args):
            look = super().by_hand(*args)
            return Look(look.place, look.why, look.hands, took=1500.0)

    slow = Slow()
    stage = Stage(paths=THINGS, closer=slow)
    stage.told.eager = True
    stage.play(9, one(lambda t: LIPS), lambda t: [])
    assert len(slow.asked) <= 7  # each 1.5 s one is followed by as long without


def test_an_old_answer_is_not_a_new_sighting():
    """The detector is skipped: nothing is seen, however sure it was before."""
    watcher = Watcher(at=lambda box: [Detection(0, "mouse", box, 0.7)])
    box = [thing("mouse", (300, 300), (50, 30), 0.6)]
    stage = Stage(paths=THINGS, closer=watcher).play(1, lambda t: [], lambda t: box)
    seen, hits = stage.item("mouse_01").last_seen, stage.item("mouse_01").hits
    asked = len(watcher.asked)
    stage.play(2, lambda t: [], lambda t: None)
    item = stage.item("mouse_01")
    assert (item.last_seen, item.hits, item.observed) == (seen, hits, False)
    assert len(watcher.asked) == asked and stage.told.looked == []


def test_only_by_hands_and_only_in_the_whole_picture():
    """What the Object Inspector switches between."""
    cup = lambda t: [thing("cup", CHEST, (40, 45), 0.9)]  # noqa: E731
    hands_only = Stage(paths=THINGS, closer=Watcher(lambda hand: []))
    hands_only.told.whole, hands_only.told.eager = False, True
    assert hands_only.play(3, one(lambda t: CHEST), cup).told.items.confirmed() == []
    near = lambda hand: [thing("cup", hand, (40, 45), 0.7)]  # noqa: E731
    found = Stage(paths=THINGS, closer=Watcher(near))
    found.told.whole, found.told.eager = False, True
    [item] = found.play(3, lambda t: Person(left=CHEST, right=None), cup).told.items.confirmed()
    assert item.sources == {"closer"} and item.reason.endswith("only in closer looks")
    whole = Watcher(near)
    Stage(paths=Paths(closer=False, movement=False, video=False), closer=whole).play(
        3, one(lambda t: CHEST), cup
    )
    assert whole.asked == []


# What is told of it


def test_what_the_inspector_is_shown():
    play = Play()
    engine = Interactions(paths=THINGS, closer=Watcher(at=lambda box: []))
    play.room._interactions = engine
    observe = play.room.observe
    play.room.observe = lambda seen, image: observe(seen, image, inspect=True)

    def things(t):
        return [
            thing("cup", TABLE, (40, 45), 0.9),
            thing("remote", (800, 300), (30, 60), 0.35),
            thing("teddy bear", (200, 300), (60, 60), 0.7),
        ]

    play.play(3, one(lambda t: (560, 240)), things)
    view = play.view
    json.dumps(view)  # it all goes to the browser
    [cup] = view["object_tracks"]
    assert (cup["track"], cup["sources"], cup["stability"]) == (1, ["whole"], 1.0)
    assert cup["reason"] == "Seen repeatedly" and cup["since"] < cup["last_seen"]
    inspection = view["inspection"]
    told = {c["names"][0][0]: c for c in inspection["candidates"]}
    assert (told["cup"]["state"], told["cup"]["id"]) == ("confirmed", "cup_01")
    assert (told["remote"]["state"], told["remote"]["id"]) == ("unsure", None)
    assert told["remote"]["whole"] == 0.35 and told["remote"]["closer"] is None
    assert told["teddy bear"]["reason"] == "Not a kind that is followed"
    assert {h["hand"] for h in inspection["hands"]} == {"left", "right"}
    left = next(h for h in inspection["hands"] if h["hand"] == "left")
    assert left["at"] == pytest.approx([560, 240]) and left["scale"] == pytest.approx(SCALE, abs=9)
    looks = [c for v in play.views.values() for c in v.get("inspection", {}).get("crops", [])]
    assert all(crop["why"] in ("hand", "candidate") for crop in looks)
    # And nothing of it for those who didn't ask
    assert "inspection" not in observe_plainly()


def test_only_what_is_believed_is_to_be_shown_of_the_kinds_that_are_followed():
    window = thing("cell phone", (900, 200), (120, 200), 0.6)
    play = Play()
    play.play(
        0.1, one(lambda t: LAP), lambda t: [window, thing("teddy bear", (200, 300), (60, 60))]
    )
    view = play.view
    assert view["object_tracks"] == []  # seen once: nothing is said of it yet
    assert view["others"] == [1]  # and it isn't shown by the detector's word alone either
    # With things not followed there is only the detector's word
    play = Play()
    play.room._interactions.paths = Paths(objects=False, video=False)
    assert "others" not in play.play(0.1, one(lambda t: LAP), lambda t: [window]).view


def observe_plainly():
    return Play().play(1, one(lambda t: LAP), lambda t: [thing("cup", TABLE)]).view


def test_another_name_the_detector_did_not_give_is_not_made_up():
    play = Play()
    observe = play.room.observe
    play.room.observe = lambda seen, image: observe(seen, image, inspect=True)
    play.play(2, one(lambda t: LAP), lambda t: [thing("mouse", (300, 300), (50, 30), 0.8)])
    [mouse] = play.view["inspection"]["candidates"]
    assert mouse["names"] == [["mouse", 0.8]] and [n for n, _ in mouse["lately"]] == ["mouse"]


def test_the_box_stays_where_it_is_when_the_camera_turns():
    camera = lambda t: (40 * min(t, 3), 0)  # noqa: E731
    clock = lambda t: [thing("clock", (300 + camera(t)[0], 100), (60, 60))]  # noqa: E731
    stage = Stage().play(6, lambda t: [], clock, camera=camera)
    assert [i.id for i in stage.told.items.confirmed()] == ["clock_01"]
    assert np.allclose(stage.item("clock_01").centre, (420, 100))
    assert stage.kinds == []
