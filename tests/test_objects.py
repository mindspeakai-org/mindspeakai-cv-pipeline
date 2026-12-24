"""Following things from frame to frame, from made-up boxes."""

import numpy as np
import pytest
from acting import path, thing

from cvpipeline.objects import Items, sightings

FRAME = 1 / 12


class Watch:
    def __init__(self):
        self.items = Items()
        self.new, self.gone = [], []
        self.now = 0.0

    def play(self, seconds, found, camera=lambda t: (0, 0), image=None, people=()):
        """`found(t)` is what the detector sees, or None for a frame it doesn't look at."""
        end = self.now + seconds
        while self.now < end - 1e-9:
            seen = found(self.now)
            if seen is None:
                self.items.skip(self.now, camera(self.now))
            else:
                new, gone = self.items.update(self.now, seen, image, camera(self.now), people)
                self.new += new
                self.gone += gone
            self.now += FRAME
        return self

    @property
    def ids(self):
        return sorted(item.id for item in self.items.confirmed())

    def one(self):
        (item,) = self.items.confirmed()
        return item


def test_a_thing_is_tentative_then_visible_then_stationary():
    watch = Watch().play(0.1, lambda t: [thing("bottle", (300, 300))])
    assert watch.ids == [] and watch.items.items[0].state == "tentative"
    watch.play(0.3, lambda t: [thing("bottle", (300, 300))])
    assert watch.one().state == "visible"
    watch.play(1, lambda t: [thing("bottle", (300, 300))])
    assert watch.one().state == "stationary" and watch.one().id == "bottle_01"


def test_one_false_box_starts_nothing():
    watch = Watch().play(3, lambda t: [thing("bottle", (300, 300))] if t < 0.05 else [])
    assert watch.items.items == []


def test_a_weak_box_continues_something_but_never_starts_it():
    watch = Watch().play(2, lambda t: [thing("bottle", (300, 300), confidence=0.25)])
    assert watch.ids == []
    watch.play(1, lambda t: [thing("bottle", (300, 300))])
    watch.play(3, lambda t: [thing("bottle", (300, 300), confidence=0.25)])
    assert watch.one().observed and watch.one().confidence == 0.25


def test_a_carried_thing_keeps_its_number():
    """Fast enough to jump by more than its own width between two frames."""

    def found(t):
        return [thing("bottle", path(t, (0, (100, 300)), (1, (100, 300)), (2.5, (800, 250))))]

    watch = Watch().play(1.9, found)
    assert watch.one().state == "moving"
    watch.play(2, found)
    assert watch.ids == ["bottle_01"] and watch.one().state == "stationary"


def test_two_of_a_kind_keep_their_numbers_when_they_pass():
    """One is carried behind the other, and which is which is told by size and colour."""
    image = np.full((540, 960, 3), 200, np.uint8)
    image[:, :] = (200, 200, 200)

    def found(t):
        moving = path(t, (0, (200, 300)), (1, (200, 300)), (4, (600, 240)))
        return [thing("bottle", moving, (24, 60)), thing("bottle", (400, 330), (24, 60))]

    watch = Watch().play(1, found, image=image)
    start = {round(i.centre[0]): i.id for i in watch.items.confirmed()}
    watch.play(4, found, image=image)
    end = {round(i.centre[0]): i.id for i in watch.items.confirmed()}
    assert watch.ids == ["bottle_01", "bottle_02"]
    assert start[200] == end[600] and start[400] == end[400]


def test_different_kinds_are_numbered_apart():
    def found(t):
        return [
            thing("bottle", (300, 300)),
            thing("cup", (400, 310)),
            thing("sofa", (500, 400), (400, 200)),
        ]

    watch = Watch().play(1, found)
    assert watch.ids == ["bottle_01", "cup_01", "sofa_01"]
    assert not next(i for i in watch.items.confirmed() if i.id == "sofa_01").portable


def test_a_short_miss_is_bridged_and_a_long_one_is_not():
    watch = Watch().play(1, lambda t: [thing("bottle", (300, 300))])
    item = watch.one()
    watch.play(1.5, lambda t: [])
    assert item.state == "temporarily_lost" and not item.observed
    assert item.last_seen == pytest.approx(11 * FRAME)
    watch.play(1, lambda t: [thing("bottle", (300, 300))])
    assert watch.one() is item and item.observed
    watch.play(6, lambda t: [])
    assert watch.gone == [item] and item.state == "no_longer_visible"


def test_hidden_behind_someone_it_is_kept_for_longer():
    watch = Watch().play(1, lambda t: [thing("bottle", (300, 300))])
    item = watch.one()
    watch.play(8, lambda t: [], people=[(200, 100, 400, 500)])
    assert item.state == "temporarily_lost" and watch.gone == []


def test_found_again_in_the_same_place_it_is_the_same_and_elsewhere_it_is_not_said_to_be():
    watch = Watch().play(1, lambda t: [thing("bottle", (300, 300))])
    watch.play(7, lambda t: [])
    watch.play(1, lambda t: [thing("bottle", (303, 299))])
    assert watch.ids == ["bottle_01"]
    watch.play(7, lambda t: [])
    watch.play(1, lambda t: [thing("bottle", (600, 299))])
    assert watch.ids == ["bottle_02"]


def test_skipped_frames_are_not_sightings_nor_misses():
    watch = Watch().play(1, lambda t: [thing("bottle", (300, 300))])
    item, seen = watch.one(), watch.one().last_seen
    hits = item.hits
    watch.play(0.4, lambda t: None)
    assert (item.last_seen, item.hits, item.misses) == (seen, hits, 0)
    assert not item.observed and item.trail[-1][0] == seen
    assert item.trust(watch.now) < item.clarity


def test_a_camera_that_turns_moves_nothing():
    def shift(t):
        return path(t, (0, (0, 0)), (1, (0, 0)), (3, (-300, 40)))

    watch = Watch().play(
        4, lambda t: [thing("bottle", np.array([700, 300]) + shift(t))], camera=shift
    )
    assert watch.ids == ["bottle_01"] and watch.one().state == "stationary"
    assert watch.one().rest.place == pytest.approx([700, 300], abs=2)


def test_its_box_moves_with_the_camera_while_it_is_not_seen():
    watch = Watch().play(1, lambda t: [thing("bottle", (700, 300))])
    watch.play(0.2, lambda t: None, camera=lambda t: (-100, 0))
    assert watch.one().centre == pytest.approx([600, 300])


def test_a_hidden_thing_goes_where_the_hand_goes_but_was_not_seen_there():
    watch = Watch().play(1, lambda t: [thing("bottle", (300, 300))])
    item, seen = watch.one(), watch.one().last_seen
    watch.play(0.1, lambda t: [])
    item.expect(np.array([350, 250]))
    assert item.centre == pytest.approx([350, 250])
    assert item.guided and not item.observed and item.last_seen == seen


def test_a_part_surer_than_the_whole_is_not_a_second_thing():
    whole, face = (300, 300), (290, 300)
    # The face of a clock is a clock too, whichever of the two is surer
    for sure in (0.55, 0.9):
        found = [thing("clock", face, (60, 100), 0.7), thing("clock", whole, (100, 140), sure)]
        (only,) = sightings(found)
        assert only.box == found[1].bbox and only.score == max(0.7, sure)
    # What a closer look saw of the whole counts as seen there
    (only,) = sightings(found[:1], [thing("clock", whole, (100, 140), 0.6)])
    assert only.whole == {"clock": 0.7} and only.closer == {"clock": 0.6}


def test_a_box_round_several_things_or_far_larger_is_not_one_of_them():
    cups = [thing("cup", (300, 300), (40, 45), 0.8), thing("cup", (350, 300), (40, 45), 0.7)]
    boxes = {s.box for s in sightings([*cups, thing("cup", (325, 300), (100, 60), 0.5)])}
    assert {cup.bbox for cup in cups} < boxes
    # Nor is a weak box, of which there are many round something small and unclear
    mouse = [thing("mouse", (300, 300), (60, 40), 0.45), thing("mouse", (310, 300), (90, 60), 0.3)]
    assert len(sightings(mouse)) == 2
    window = thing("phone", (400, 300), (300, 400), 0.5)
    assert len(sightings([thing("phone", (400, 300), (30, 60), 0.8), window])) == 2


def test_a_clock_and_its_face_keep_one_number():
    items = Items()
    face = thing("clock", (290, 300), (60, 100), 0.9)
    whole = thing("clock", (300, 300), (100, 140), 0.8)
    for i in range(12):  # first only the face is found, then both, then only the whole
        items.update(0.25 * i, [[face], [face, whole], [whole]][i // 4])
    assert [item.id for item in items.confirmed()] == ["clock_01"]


def test_one_thing_under_two_names_is_one_thing():
    found = [thing("cup", (300, 300), (40, 45), 0.6), thing("phone", (301, 300), (40, 44), 0.5)]
    (only,) = sightings(found)
    assert only.scores == {"cup": 0.6, "phone": 0.5}
    # but a book on a table is two
    assert (
        len(
            sightings([thing("book", (300, 300), (60, 40)), thing("table", (300, 320), (300, 120))])
        )
        == 2
    )


def test_the_parts_of_an_open_laptop_are_not_books():
    """The lid is sometimes found as a book, more surely than the whole is as a laptop."""
    whole, lid = ((600, 420), (300, 210)), ((525, 410), (140, 185))

    def found(t):
        parts = [thing("book", *lid, 0.56)] if t > 1 else []
        return [thing("laptop", *whole, 0.45 if t > 1 else 0.7), *parts]

    assert Watch().play(3, found).ids == ["laptop_01"]
    beside = [thing("laptop", *whole, 0.7), thing("book", (850, 480), (90, 60), 0.7)]
    assert Watch().play(3, lambda t: beside).ids == ["book_01", "laptop_01"]


def test_a_cup_called_a_phone_for_a_while_stays_a_cup():
    def found(t):
        return [thing("phone" if 1 < t < 3 else "cup", (300, 300), (40, 45), 0.55)]

    watch = Watch().play(4, found)
    assert watch.ids == ["cup_01"]


def test_a_cup_half_hidden_in_a_hand_and_called_a_remote_is_the_cup():
    watch = Watch().play(1, lambda t: [thing("cup", (300, 300), (40, 45))])

    def fist(t):
        watch.one().expect(np.array([330, 280]))  # where the hand that holds it is now
        return [thing("remote", (350, 300), (45, 55), 0.7)]

    watch.play(1, fist)
    assert watch.ids == ["cup_01"]
    assert watch.one().observed and watch.one().centre == pytest.approx([350, 300])


def test_a_fist_called_a_remote_starts_nothing():
    watch = Watch().play(2, lambda t: [thing("remote", (300, 300), (40, 40), 0.47)])
    assert watch.ids == []


def test_after_a_gap_only_what_rested_may_be_the_same():
    def found(t):
        return [thing("bottle", (300, 300)), thing("cup", (400 + 150 * t, 300), (40, 45))]

    watch = Watch().play(2, found)
    assert watch.ids == ["bottle_01", "cup_01"]
    watch.items.interrupt()
    assert watch.ids == ["bottle_01"]
    watch.items.forget()
    assert watch.ids == []


def test_what_is_kept_is_bounded():
    watch = Watch().play(30, lambda t: [thing("bottle", (300, 300))])
    assert len(watch.one().trail) <= 5 / FRAME + 2


# What it takes to be shown


class Looks:
    """`Items` with somebody who looks closer: at what is unsure, `every` so many seconds, seeing
    `closer(t)` there."""

    def __init__(self, closer=lambda t: [], every=0.5, answers=True):
        self.items = Items()
        self.items.looks_closer = True
        self.closer, self.every, self.answers = closer, every, answers
        self.now, self.last, self.looks = 0.0, -9.0, 0

    def play(self, seconds, found, image=None):
        end = self.now + seconds
        while self.now < end - 1e-9:
            looked, near = [], []
            if self.answers and self.now - self.last >= self.every and self.items.unsure():
                looked, near, self.last = [(0, 0, 960, 540)], self.closer(self.now), self.now
                self.looks += 1
            self.items.update(self.now, found(self.now), image, (0, 0), [], near, looked)
            self.now += FRAME
        return self

    @property
    def shown(self):
        return [item.category for item in self.items.confirmed()]

    @property
    def why(self):
        return [candidate.reason for candidate in self.items.candidates]


WANTED = [
    "phone", "mouse", "keyboard", "clock", "cup", "bottle", "glass", "handbag", "backpack",
    "suitcase", "remote", "laptop", "book", "scissors", "toothbrush", "spoon", "fork", "bowl",
]  # fmt: skip


@pytest.mark.parametrize("name", WANTED)
def test_every_kind_wanted_is_followed_and_numbered(name):
    label = {"phone": "cell phone", "glass": "wine glass"}.get(name, name)
    watch = Watch().play(2, lambda t: [thing(label, (300, 300), (60, 60))])
    assert watch.ids == [f"{name}_01"]


def test_what_is_called_nothing_known_is_not_forced_into_a_kind():
    watch = Watch().play(2, lambda t: [thing("teddy bear", (300, 300))])
    assert watch.items.items == [] and watch.items.candidates == []


def mouse(sure, at=(300, 300)):
    return lambda t: [thing("mouse", at, (50, 30), sure)]


def test_seen_ever_so_often_a_weak_box_alone_shows_nothing():
    """What looks a little like a mouse does so in every frame."""
    looks = Looks(answers=False).play(20, mouse(0.33))
    assert looks.shown == [] and looks.why == ["Too unsure: 0.33, needs 0.40"]
    assert [item.category for item in looks.items.items] == ["mouse"]  # still a candidate


def test_a_weak_box_and_a_closer_look_that_agree_show_it():
    looks = Looks(mouse(0.6)).play(3, mouse(0.33))
    assert looks.shown == ["mouse"]
    item = looks.items.items[0]
    assert item.sources == {"whole", "closer"} and item.look == pytest.approx(0.6)
    assert item.reason == "Seen repeatedly, and a closer look agrees"


def test_a_closer_look_that_sees_nothing_there_speaks_against_it():
    """A window called a phone, in every frame."""

    def window(t):
        return [thing("phone", (300, 200), (50, 90), 0.6)]

    looks = Looks(lambda t: []).play(10, window)
    assert looks.shown == []
    assert looks.why == ["Not sure enough with a closer look (0.00) as well: 0.30, needs 0.45"]
    # and if it can't be looked at closer, the whole picture has to do, after a while
    looks = Looks(answers=False).play(2, window)
    assert looks.shown == [] and looks.why == ["Waiting for a closer look"]
    assert looks.play(2, window).shown == ["phone"]


def test_what_is_very_sure_waits_for_nobody():
    assert Looks(answers=False).play(0.5, mouse(0.85)).shown == ["mouse"]


def test_something_far_too_large_for_what_it_is_called_needs_more():
    image = np.full((540, 960, 3), 90, np.uint8)

    def door(sure):
        return lambda t: [thing("phone", (400, 270), (300, 500), sure)]

    looks = Looks(answers=False).play(5, door(0.65), image)
    assert looks.shown == [] and looks.why == [
        "Too large for a mobile phone, unless surer than 0.70"
    ]
    assert Looks(answers=False).play(5, door(0.8), image).shown == ["phone"]


def test_a_thing_at_rest_is_kept_for_as_long_as_it_is_seen():
    """A clock on a wall doesn't move, and is no less a clock for that."""
    watch = Watch().play(600, lambda t: [thing("clock", (300, 100), (50, 50), 0.6)])
    assert watch.ids == ["clock_01"] and watch.one().state == "stationary"
    assert watch.one().first_seen == 0


def test_two_names_that_are_equally_likely_are_no_name():
    def either(t):
        return [
            thing("phone", (300, 300), (40, 60), 0.55),
            thing("remote", (300, 300), (40, 60), 0.6),
        ]

    looks = Looks(answers=False).play(5, either)
    assert looks.shown == []
    assert looks.why == ["Conflicting names: remote control or mobile phone"]


def test_what_became_of_everything_seen_is_told():
    def found(t):
        return [
            thing("bottle", (300, 300)),
            thing("bottle", (303, 320), (22, 58), 0.5),  # a second box on it
            thing("spoon", (600, 300), (20, 20), 0.21),
        ]

    watch = Watch().play(1, found)
    told = {c.sighting.best: (c.item and c.item.id, c.reason) for c in watch.items.candidates}
    assert told["spoon"] == (None, "Too unsure: 0.21, needs 0.25")
    reasons = [c.reason for c in watch.items.candidates]
    assert "Seen repeatedly" in reasons and "On Bottle #01 already" in reasons


def test_looked_at_in_vain_it_is_not_looked_at_as_something_new_when_it_flickers():
    def flickers(t):
        return mouse(0.3)(t) if t % 1 < 0.4 else []

    looks = Looks(every=0.0).play(1, flickers)
    first = looks.items.items or looks.items._dull
    seen = first[0].looks
    looks.play(3, flickers)
    assert (looks.items.items or looks.items._dull)[0].looks > seen > 0  # counted on, not anew


def test_a_look_while_it_was_blurred_does_not_hide_what_is_then_seen_clearly():
    """A glass on its way to the mouth: a closer look saw nothing in the blur."""

    def clearer(t):
        return mouse(0.45 if t < 0.6 else 0.7)(t)

    looks = Looks(every=0.5).play(0.6, clearer)
    assert looks.shown == [] and looks.items.items[0].look == 0
    looks.answers = False
    looks.play(0.5, clearer)
    # That look is out of date, so it is due another, as if none had been
    (item,) = looks.items.items
    assert item.look is None and item.looks == 0 and item in looks.items.unsure()
    looks.play(3, clearer)  # and if nobody looks, the whole picture has to do
    assert looks.shown == ["mouse"]


def test_a_look_in_vain_at_what_was_as_clear_then_still_counts():
    looks = Looks(every=0.5).play(5, mouse(0.7))
    assert looks.shown == [] and looks.items.items[0].look == 0


def test_a_look_that_cut_something_off_still_counts_for_what_it_did_find():
    items = Items()
    items.looks_closer = True
    for step in range(8):
        near = mouse(0.5)(0) if step == 4 else []  # and `looked` says it saw no thing whole
        items.update(step * FRAME, mouse(0.42)(0), None, (0, 0), [], near, [])
    assert [item.category for item in items.confirmed()] == ["mouse"]
    assert items.confirmed()[0].reason == "Seen repeatedly, and a closer look agrees"


def test_a_part_of_a_thing_is_not_a_second_thing():
    def found(t):
        cap = thing("bottle", (300, 255), (20, 20), 0.6)  # it sticks out
        return [thing("bottle", (300, 300), (40, 100), 0.7), cap]

    watch = Watch().play(3, found)
    assert watch.ids == ["bottle_01"] and watch.one().box[3] == 350
    assert "On Bottle #01 already" in [c.reason for c in watch.items.candidates]


# What it is called


def called(*names, size=(40, 60), at=(300, 300)):
    """`names`: (until this second, name, confidence)."""

    def found(t):
        name, sure = next((name, sure) for until, name, sure in names if t < until)
        return [thing(name, at, size, sure)]

    return found


def test_a_phone_called_something_else_now_and_then_stays_a_phone():
    def found(t):
        name = {2: "remote", 5: "mouse"}.get(int(t * 2) % 8, "phone")
        return [thing(name, (300, 300), (40, 60), 0.6)]

    watch = Watch().play(10, found)
    assert watch.ids == ["phone_01"] and watch.one().track == 1
    assert watch.one().stability > 0.6


def test_a_wrong_name_is_put_right_when_the_evidence_is_for_another():
    watch = Watch().play(1, called((1, "remote", 0.55)))
    assert watch.ids == []  # a fist is called a remote as readily as that
    watch = Watch().play(1.5, called((1.5, "remote", 0.7), (99, "mouse", 0.7)))
    assert watch.ids == ["remote_01"]
    watch.play(0.5, called((99, "mouse", 0.7)))
    assert watch.ids == ["remote_01"]  # not at once
    watch.play(4, called((99, "mouse", 0.7)))
    assert watch.ids == ["mouse_01"]
    assert watch.one().track == 1 and watch.one().first_seen == 0  # it is the same thing


def test_it_takes_more_to_become_something_of_another_sort():
    """Every third time a cup is called a phone. That is common, with a hand round it."""

    def found(t):
        return [thing("phone" if int(t * 12) % 3 == 0 else "cup", (300, 300), (40, 60), 0.6)]

    assert Watch().play(8, found).ids == ["cup_01"]


def test_what_it_is_called_at_a_face_does_not_count():
    watch = Watch().play(2, called((99, "cup", 0.6)))
    item = watch.one()
    item.at_face = True
    watch.play(5, called((99, "phone", 0.7)))
    assert watch.one() is item and item.category == "cup"
    item.at_face = False
    watch.play(5, called((99, "phone", 0.7)))
    assert item.category == "phone"


def test_another_thing_in_the_same_place_is_another_thing():
    """In a hand a red cup is swapped for a blue phone: it isn't the cup under another name."""
    red, blue = (
        np.full((540, 960, 3), colour, np.uint8) for colour in ((30, 30, 200), (200, 60, 20))
    )
    watch = Watch().play(2, called((99, "remote", 0.8)), image=red)
    before = watch.one().track
    watch.play(6, called((99, "mouse", 0.8)), image=blue)
    assert watch.one().category == "mouse"
    assert watch.one().track != before and watch.one().first_seen > 1.9


def test_things_side_by_side_do_not_share_their_evidence():
    def found(t):
        return [
            thing("keyboard", (300, 300), (200, 50), 0.7),
            thing("mouse", (440, 300), (40, 30), 0.6),
            thing("phone", (500, 300), (40, 60), 0.7),
        ]

    watch = Watch().play(5, found)
    assert watch.ids == ["keyboard_01", "mouse_01", "phone_01"]
    assert all(item.stability == 1 for item in watch.items.confirmed())
    assert sorted(item.track for item in watch.items.confirmed()) == [1, 2, 3]


def test_the_whole_picture_and_a_closer_look_at_one_thing_make_one_thing():
    [one] = sightings(
        [thing("phone", (300, 300), (40, 60), 0.4), thing("remote", (301, 300), (40, 60), 0.5)],
        [thing("phone", (299, 301), (41, 61), 0.7)],
    )
    assert one.best == "phone" and one.score == 0.7
    assert one.whole == {"phone": 0.4, "remote": 0.5} and one.closer == {"phone": 0.7}


def test_a_camera_that_turns_makes_no_second_mouse():
    def camera(t):
        return (120 * min(t, 3), 0)

    watch = Watch().play(6, lambda t: mouse(0.7, (300 + camera(t)[0], 300))(t), camera=camera)
    assert watch.ids == ["mouse_01"] and watch.one().state == "stationary"


# Which is which, and for how long it is called what it is called


def test_a_candidate_beside_a_thing_does_not_take_its_place():
    """Round a phone in a hand the detector draws now a small box, now a large one. The second is a
    candidate while both are there. When only that one is left, it is still the phone."""
    small, large = ((300, 310), (44, 44)), ((310, 290), (62, 68))
    watch = Watch().play(1, lambda t: [thing("phone", *small, 0.6)])
    watch.play(0.5, lambda t: [thing("phone", *small, 0.45), thing("phone", *large, 0.31)])
    assert len(watch.items.items) == 2
    watch.play(2, lambda t: [thing("phone", *large, 0.5)])
    assert watch.ids == ["phone_01"] and watch.one().observed


def test_a_thing_that_is_not_seen_does_not_take_what_is_seen_of_another():
    """A notebook is no longer found. The keyboard beside it is, and a little like a book as
    well, and there is a weak box round it that the keyboard could have instead."""
    book, keys = ((300, 500), (260, 30)), ((700, 400), (190, 62))
    watch = Watch().play(2, lambda t: [thing("book", *book, 0.7), thing("keyboard", *keys, 0.7)])

    def found(t):
        return [
            thing("keyboard", *keys, 0.64),
            thing("book", *keys, 0.3),
            thing("laptop", (705, 375), (206, 119), 0.24),
        ]

    watch.play(2, found)
    seen = {item.id: item for item in watch.items.confirmed()}
    assert seen.keys() == {"book_01", "keyboard_01"}
    assert not seen["book_01"].observed and seen["book_01"].centre == pytest.approx(book[0])
    assert seen["keyboard_01"].observed and seen["keyboard_01"].centre == pytest.approx(keys[0])


def test_a_mouse_called_a_phone_for_seconds_on_end_stays_a_mouse():
    """Seen from the side a flat mouse is a phone to the detector, as surely as it was a mouse."""
    watch = Watch().play(15, called((99, "mouse", 0.8)))
    watch.play(7, called((99, "phone", 0.77)))
    assert watch.ids == ["mouse_01"]
    watch.play(3, called((99, "mouse", 0.8)))
    assert watch.ids == ["mouse_01"] and watch.one().track == 1


def test_called_what_it_was_called_before_it_has_the_number_it_had():
    watch = Watch().play(1.5, called((99, "remote", 0.7)))
    watch.play(5, called((99, "mouse", 0.7)))
    assert watch.ids == ["mouse_01"]
    watch.play(20, called((99, "remote", 0.8)))
    assert watch.ids == ["remote_01"] and watch.one().track == 1


def test_one_thing_under_names_that_are_nothing_alike_is_one_thing():
    """An armchair is a chair and a sofa to the detector, in the same frame."""
    both = [thing("chair", (300, 300), (200, 300), 0.5), thing("sofa", (302, 300), (200, 296), 0.8)]
    assert len(sightings(both)) == 1
    assert Watch().play(3, lambda t: both).ids == ["sofa_01"]
    # and what is in the place of something shown is that thing, whatever it is called now
    watch = Watch().play(2, lambda t: [thing("laptop", (600, 400), (300, 70), 0.7)])
    watch.play(1, lambda t: [thing("phone", (600, 400), (300, 70), 0.6)])
    assert watch.ids == ["laptop_01"] and watch.one().observed


def test_boxes_too_weak_to_begin_a_thing_do_not_make_it_another():
    """Under the hands a keyboard is a little like a book, for as long as they are on it."""
    at = ((300, 300), (260, 60))
    watch = Watch().play(2, lambda t: [thing("keyboard", *at, 0.7)])
    watch.play(30, lambda t: [thing("book", *at, 0.45), thing("keyboard", *at, 0.3)])
    assert watch.ids == ["keyboard_01"] and watch.one().stability == 1


def test_a_third_name_does_not_keep_a_wrong_one():
    """Shown first as a book, it is a keyboard twice as clearly, and something of a laptop too."""
    at = ((300, 300), (260, 60))
    watch = Watch().play(1, lambda t: [thing("book", *at, 0.6)])
    assert watch.ids == ["book_01"]
    seen = [thing("keyboard", *at, 0.7), thing("laptop", *at, 0.65), thing("book", *at, 0.5)]
    watch.play(8, lambda t: seen)
    assert watch.ids == ["keyboard_01"] and watch.one().track == 1


def test_a_new_session_knows_nothing_of_the_last():
    Watch().play(3, called((99, "remote", 0.8)))
    fresh = Items()
    assert not fresh.items and not fresh.candidates
    watch = Watch().play(2, called((99, "mouse", 0.6)))
    assert watch.one().names.keys() == {"mouse"} and watch.one().track == 1
