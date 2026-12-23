"""A second look by a hand: where it looks, and where what it finds is in the whole picture."""

import numpy as np
import pytest

from cvpipeline.closer import SQUARE, CloserLook, back, square
from cvpipeline.objects import Items
from cvpipeline.scene import Detection

SHAPE = (720, 1280, 3)
HAND, SCALE = np.array([600.0, 300.0]), 100
SIDE = int(SQUARE * SCALE)


class Detector:
    """Finds what it is told to, in the pixels of whatever it is shown."""

    def __init__(self, *found):
        self.found, self.shown = list(found), []

    def detect(self, image, weak_people=None, weak_objects=None):
        self.shown.append(image)
        if isinstance(self.found[0], Exception):
            raise self.found[0]
        return self.found


def seen(label, box, confidence=0.6):
    return Detection(0, label, box, confidence)


def test_the_square_is_round_the_hand_in_the_pictures_own_pixels():
    assert square(SHAPE, HAND, SCALE) == (420, 120, 780, 480)
    image = np.zeros(SHAPE, np.uint8)
    image[290:310, 590:610] = 255  # the hand
    detector = Detector(seen("bottle", (170, 110, 200, 190)))
    found = CloserLook(detector).look(image, HAND, SCALE)
    assert detector.shown[0].shape == (SIDE, SIDE, 3)
    assert detector.shown[0][170:190, 170:190].min() == 255
    assert found == [seen("bottle", (590, 230, 620, 310))]


@pytest.mark.parametrize("hand, corner", [((10, 15), (0, 0)), ((1275, 700), (920, 360))])
def test_at_the_edge_of_the_picture_it_is_moved_inside(hand, corner):
    x1, y1, x2, y2 = square(SHAPE, np.array(hand, float), SCALE)
    assert (x1, y1) == corner and (x2 - x1, y2 - y1) == (SIDE, SIDE)


@pytest.mark.parametrize("shape, scale", [(SHAPE, 15), ((240, 320, 3), 70), ((1280, 720, 3), 150)])
def test_no_look_where_there_is_nothing_more_to_see(shape, scale):
    """The hand is too far away, or so near that the square is nearly the whole picture."""
    detector = Detector(seen("bottle", (1, 1, 5, 9)))
    middle = np.array([shape[1] / 2, shape[0] / 2])
    assert CloserLook(detector).look(np.zeros(shape, np.uint8), middle, scale) is None
    assert not detector.shown


def test_somebody_near_a_wide_camera_is_still_looked_at():
    # The square is no higher than the picture, and that is far wider
    assert square(SHAPE, HAND, 300) == (240, 0, 960, 720)


def test_only_small_whole_things_by_the_hand_are_kept():
    place = square(SHAPE, HAND, SCALE)
    whole = seen("cup", (160, 160, 210, 210))
    found = [
        whole,
        seen("bottle", (0, 150, 140, 230)),  # cut by the square's edge: it may be anything
        seen("cell phone", (250, 250, 280, 300)),  # not by the hand
        seen("laptop", (100, 100, 250, 220)),  # the whole picture shows that better
        seen("remote", (170, 170, 190, 220)),  # a fist, more likely
        seen("chair", (150, 150, 250, 250)),  # nothing one holds
        seen("person", (60, 0, 220, 359)),
    ]
    assert [d.label for d in back(found, place, SHAPE, HAND, SCALE)] == ["cup"]
    # At the picture's own edge a thing isn't cut by the square
    hand = np.array([10.0, 15.0])
    corner = square(SHAPE, hand, SCALE)
    kept = back([seen("cup", (0, 0, 40, 40))], corner, SHAPE, hand, SCALE)
    assert [d.bbox for d in kept] == [(0, 0, 40, 40)]


def test_a_detector_that_fails_there_is_not_asked_again():
    detector = Detector(RuntimeError("out of memory"))
    closer = CloserLook(detector)
    image = np.zeros(SHAPE, np.uint8)
    assert closer.look(image, HAND, SCALE) is None and closer.look(image, HAND, SCALE) is None
    assert closer.problem == "out of memory" and len(detector.shown) == 1


def test_what_both_looks_see_is_one_thing_and_keeps_its_name():
    items, image = Items(), np.zeros(SHAPE, np.uint8)
    whole, closer = (590, 230, 620, 310), (592, 228, 622, 312)
    for i in range(12):
        # Every third frame only the closer look finds it
        found = [seen("bottle", closer, 0.7)] + ([seen("bottle", whole)] if i % 3 else [])
        items.update(i / 10, found, image, (0, 0), [])
    assert [item.id for item in items.confirmed()] == ["bottle_01"]
