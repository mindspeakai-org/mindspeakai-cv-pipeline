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
