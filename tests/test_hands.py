"""Whose hand is it: joining the hands a model finds to the wrists of the people in view."""

import numpy as np
import pytest

from cvpipeline import gles
from cvpipeline.hands import Hand, HandReader, owned

IMAGE = np.zeros((400, 600, 3), np.uint8)


def hand(wrist, fingers=28):
    """Pointing up from a wrist, its knuckles 20 pixels away and its tips `fingers`."""
    points = np.tile(np.array(wrist, float), (21, 1))
    points[[5, 9, 13, 17]] += [[-6, -20], [-2, -20], [2, -20], [6, -20]]
    points[[8, 12, 16, 20]] += np.array([[-0.3, -1], [-0.1, -1], [0.1, -1], [0.3, -1]]) * fingers
    points[4] += (-12, -12)
    return points


def test_a_hand_belongs_to_the_wrist_it_is_joined_to():
    mine = hand((200, 200))
    assert owned([hand((280, 200)), mine], np.array([204, 198]), 90) is mine


def test_the_nearest_hand_is_not_enough():
    wrist = np.array([200, 200])
    assert owned([hand((260, 200))], wrist, 90) is None  # not joined to it
    # Near it, but as near to somebody else's wrist: whose it is can't be said
    assert owned([hand((220, 200))], wrist, 90, [np.array([240, 200])]) is None
    assert owned([hand((205, 200))], wrist, 90, [np.array([240, 200])]) is not None


def test_how_fingers_are_held():
    assert Hand(hand((0, 0), 40), 0).grasp == "open"
    assert Hand(hand((0, 0), 28), 0).grasp == "curled"
    assert Hand(hand((0, 0), 18), 0).grasp == "closed"
    assert Hand(hand((0, 0)), 0).direction == pytest.approx(96, abs=1)  # up
    assert Hand(hand((100, 100)), 0).tips_in((80, 60, 120, 80), 3) == 4


class Model:
    """Finds one hand in the middle of whatever it is shown."""

    def __init__(self):
        self.shown = []

    def detect(self, image):
        self.shown.append((image.width, image.height))
        point = type("Point", (), {"x": 0.5, "y": 0.5})
        return type("Result", (), {"hand_landmarks": [[point] * 21]})

    def close(self):
        pass


def test_only_a_square_round_the_wrist_is_read_and_given_back_in_the_frame():
    gles.ensure()  # MediaPipe's own picture needs it
    model = Model()
    reader = HandReader(lambda: model)
    found = reader.read(IMAGE, np.array([300, 200]), 100, 1.0)
    assert model.shown == [(180, 180)]
    assert found.points[0] == pytest.approx([300, 200], abs=1) and found.time == 1.0
    # At the picture's edge the square is cut, and points still land where they are
    reader.read(IMAGE, np.array([590, 200]), 100, 1.0)
    assert model.shown[-1] == (100, 180)


def test_a_hand_too_small_or_out_of_the_picture_is_not_read():
    model = Model()
    reader = HandReader(lambda: model)
    assert reader.read(IMAGE, np.array([300, 200]), 30, 1.0) is None
    assert reader.read(IMAGE, np.array([700, 200]), 100, 1.0) is None
    assert model.shown == [] and not reader.loaded


def test_without_its_model_there_are_no_fingers_and_it_says_why():
    def broken():
        raise RuntimeError("no such model")

    reader = HandReader(broken)
    assert reader.read(IMAGE, np.array([300, 200]), 100, 1.0) is None
    assert reader.problem == "no such model"
    assert reader.read(IMAGE, np.array([300, 200]), 100, 1.0) is None


def test_the_real_model_finds_no_hand_in_an_empty_picture():
    try:
        reader = HandReader()
        found = reader.read(IMAGE, np.array([300, 200]), 100, 1.0)
        if reader.problem:
            pytest.skip(f"the hand model can't run here: {reader.problem}")
        assert found is None
    finally:
        reader.close()
