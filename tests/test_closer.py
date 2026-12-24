"""A closer look: where it looks, where what it finds is in the whole picture, and what it leaves
out. The pictures and the detector's answers are made up."""

import numpy as np
import pytest

from cvpipeline import closer
from cvpipeline.closer import CloserLook, HandAt, back, sizes
from cvpipeline.scene import Detection

SHAPE = (720, 1280, 3)
SCALE = 100
CUT_OFF = "Cut off by the edge of the crop"


def picture(shape=SHAPE):
    """Something with edges everywhere, so that no part of it counts as blurred."""
    return np.random.default_rng(1).integers(0, 255, shape, np.uint8)


def hand(x=600.0, y=300.0, side="left", scale=SCALE, along=None):
    return HandAt(side, np.array([x, y]), scale, along)


class Detector:
    """Finds what it is told to, in the pixels of whatever it is shown."""

    def __init__(self, *found):
        self.found, self.shown = list(found), []

    def detect(self, image, weak_people=None, weak_objects=None):
        self.shown.append(image)
        if self.found and isinstance(self.found[0], Exception):
            raise self.found[0]
        return self.found


def seen(label, box, confidence=0.6):
    return Detection(0, label, box, confidence)


def test_the_square_is_round_the_hand_in_the_pictures_own_pixels():
    image = picture()
    detector = Detector(seen("bottle", (170, 110, 200, 190)))
    look = CloserLook(detector).by_hand(image, [hand()])
    x1, y1, x2, y2 = look.place
    assert x2 - x1 == y2 - y1 == int(3.6 * SCALE)
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (600, 300)
    assert (detector.shown[0] == image[y1:y2, x1:x2]).all()  # not resized, not compressed again
    assert look.found == [seen("bottle", (x1 + 170, y1 + 110, x1 + 200, y1 + 190))]
    assert look.hands == ("left",) and look.why == "hand"


def test_it_looks_where_the_forearm_points():
    ahead = CloserLook(Detector()).by_hand(picture(), [hand(along=np.array([1.0, 0.0]))]).place
    assert (ahead[0] + ahead[2]) / 2 == 600 + closer.AHEAD * SCALE


@pytest.mark.parametrize("at, corner", [((10, 15), (0, 0)), ((1275, 700), (920, 360))])
def test_at_the_edge_of_the_picture_the_square_is_moved_inside(at, corner):
    x1, y1, x2, y2 = CloserLook(Detector()).by_hand(picture(), [hand(*at)]).place
    assert (x1, y1) == corner and (x2 - x1, y2 - y1) == (360, 360)


@pytest.mark.parametrize(
    "shape, scale, most",
    [
        ((480, 640, 3), 150, 426),  # an old webcam: a square of most of it still shows more
        ((720, 1280, 3), 250, 720),  # near a wide camera, no higher than the picture
        ((1080, 1920, 3), 250, 900),
        ((1280, 720, 3), 150, 480),  # a phone held upright
    ],
)
def test_every_size_of_camera_has_squares_worth_looking_at(shape, scale, most):
    sides = sizes(shape, scale)
    assert len(sides) >= 2 and max(sides) == most
    look = CloserLook(Detector()).by_hand(picture(shape), [hand(100, 100, scale=scale)])
    x1, y1, x2, y2 = look.place
    assert 0 <= x1 and 0 <= y1 and x2 <= shape[1] and y2 <= shape[0] and x2 - x1 == y2 - y1


def test_after_a_look_in_vain_comes_one_of_another_size():
    look = CloserLook(Detector())
    widths = [
        place[2] - place[0]
        for turn in range(4)
        if (place := look.by_hand(picture(), [hand()], turn).place)
    ]
    assert widths == [360, 220, 130, 360]


def test_a_hand_too_far_away_is_only_blur():
    detector = Detector()
    assert CloserLook(detector).by_hand(picture(), [hand(scale=15)]) is None
    assert not detector.shown


def test_nothing_is_looked_at_that_has_no_edges():
    detector = Detector()
    smear = np.full(SHAPE, 90, np.uint8)
    assert CloserLook(detector).by_hand(smear, [hand()]) is None and not detector.shown


def test_two_hands_close_together_share_one_look():
    look = CloserLook(Detector()).by_hand(picture(), [hand(560), hand(660, side="right")], turn=2)
    x1, _, x2, _ = look.place
    # Both are in it with room beside them, though one alone would have had a smaller square
    assert look.hands == ("left", "right")
    assert x1 <= 560 - closer.BY_HAND * SCALE and x2 >= 660 + closer.BY_HAND * SCALE


def test_a_look_at_a_thing_is_a_few_times_its_size():
    box = (300, 300, 340, 380)
    look = CloserLook(Detector(seen("cup", (120, 100, 160, 180)))).at(picture(), box)
    assert look.place[2] - look.place[0] == int(closer.AROUND * 80)
    assert [thing.label for thing in look.found] == ["cup"]


def test_what_fills_the_picture_is_not_looked_at_closer():
    large = (200, 100, 900, 650)
    detector = Detector()
    assert CloserLook(detector).at(picture(), large) is None and not detector.shown
    assert not CloserLook.shows_more(SHAPE, large)


PLACE = (420, 120, 780, 480)


def kept(*found, hands=None, known=(), about=None, place=PLACE):
    hands = [hand()] if hands is None else hands
    found, left_out, cut = back(list(found), place, SHAPE, hands, list(known), about)
    return [t.label for t in found], [(t.label, why) for t, why in left_out], cut


def test_only_whole_things_by_the_hand_are_new():
    found, left_out, _ = kept(
        seen("cup", (160, 160, 210, 210)),
        seen("mouse", (170, 180, 215, 205)),
        seen("cell phone", (300, 300, 330, 350)),
        seen("laptop", (100, 100, 250, 220)),
        seen("remote", (170, 170, 190, 220)),
        seen("bottle", (0, 150, 140, 230)),
        seen("person", (60, 0, 220, 359)),  # nothing it is asked about
    )
    assert found == ["cup", "mouse"]
    assert left_out == [
        ("cell phone", "Not by the hand"),
        ("laptop", "Too large to be judged from a crop"),
        ("remote", "Only in the crop, where a fist looks like one"),
        ("bottle", CUT_OFF),
    ]


def test_another_view_of_what_the_whole_picture_has_counts_wherever_it_is():
    remote = seen("remote", (300, 300, 330, 350))
    assert kept(remote)[0] == []
    assert kept(remote, known=[(722, 420, 748, 470)])[0] == ["remote"]


def test_at_the_pictures_own_edge_a_thing_is_not_cut_by_the_square():
    corner = (0, 0, 360, 360)
    found, _, _ = kept(seen("cup", (0, 0, 40, 40)), hands=[hand(10, 15)], place=corner)
    assert found == ["cup"]


def test_what_was_cut_off_says_where_to_look_next():
    keyboard = seen("keyboard", (0, 170, 260, 230))
    assert kept(keyboard)[2] == (420, 290, 680, 350)
    # A look at one thing isn't followed by one at another
    assert kept(keyboard, about=(430, 300, 480, 340))[2] == (420, 290, 680, 350)
    assert kept(keyboard, about=(600, 400, 640, 440))[2] is None
    assert kept(seen("couch", (0, 0, 360, 360)))[2] is None  # never carried


def test_a_detector_that_fails_there_is_not_asked_again():
    detector = Detector(RuntimeError("out of memory"))
    look = CloserLook(detector)
    assert look.by_hand(picture(), [hand()]) is None and look.by_hand(picture(), [hand()]) is None
    assert look.problem == "out of memory" and len(detector.shown) == 1
