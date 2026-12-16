import numpy as np
import pytest

from cvpipeline.extract import Frame
from cvpipeline.faces import Face, FaceError, FaceReader, identify
from cvpipeline.identity import STRANGER, IdentityTracker


def embedding(*direction):
    vector = np.zeros(128, np.float32)
    vector[: len(direction)] = direction
    return vector / np.linalg.norm(vector)


GALLERY = {1: np.array([embedding(1)] * 5), 2: np.array([embedding(0, 1)] * 5)}
IMAGE = np.zeros((100, 100, 3), np.uint8)


class FakeReader(FaceReader):
    """Sees one given face in the middle of the image, or none."""

    def __init__(self, face=None):
        self.face = face

    def find(self, bgr):
        return [] if self.face is None else [Face(np.array([30, 10, 40, 40]), None)]

    def embed(self, bgr, face):
        return self.face


def body(x=0.5):
    pose = np.zeros((33, 4))
    pose[0, :2] = [x, 0.3]
    pose[11, :2], pose[12, :2] = [x + 0.1, 0.5], [x - 0.1, 0.5]
    return Frame(pose, None, None, 1)


NOBODY = Frame(np.full((33, 4), np.nan), None, None, 0)


def watch(tracker, frame, face, start, seconds):
    for t in np.arange(start, start + seconds, 0.1):
        tracker.follow(frame, t, 1.0)
        tracker.look(IMAGE, frame, t, FakeReader(face), GALLERY)
    return tracker.current(GALLERY)


def test_identify():
    assert identify(embedding(1, 0.2), GALLERY) == 1
    assert identify(embedding(0, 0, 1), GALLERY) is None
    assert identify(embedding(1, 1), GALLERY) is None  # too close to call
    assert identify(embedding(1), {}) is None


def test_name_sticks_when_the_face_is_hidden():
    tracker = IdentityTracker()
    assert watch(tracker, body(), embedding(1), 0, 2) == 1
    assert watch(tracker, body(), None, 2, 10) == 1


def test_leaving_or_swapping_resets():
    tracker = IdentityTracker()
    watch(tracker, body(), embedding(1), 0, 2)
    assert watch(tracker, NOBODY, None, 2, 2) is None
    watch(tracker, body(), embedding(1), 4, 2)
    assert watch(tracker, body(0.95), None, 6, 1) is None


def test_stranger_and_someone_elses_face():
    assert watch(IdentityTracker(), body(), embedding(0, 0, 1), 0, 3) == STRANGER
    assert watch(IdentityTracker(), body(0.1), embedding(1), 0, 3) is None


def test_deleted_people_are_forgotten():
    tracker = IdentityTracker()
    watch(tracker, body(), embedding(1), 0, 2)
    assert tracker.current({2: GALLERY[2]}) is None


def test_enrolment_needs_clear_images_of_one_person():
    assert FakeReader(embedding(1)).enrol([IMAGE] * 5).shape == (5, 128)
    with pytest.raises(FaceError, match="clear enough"):
        FakeReader(None).enrol([IMAGE] * 5)

    class Changing(FakeReader):
        def embed(self, bgr, face):
            self.turn = getattr(self, "turn", 0) + 1
            return embedding(self.turn % 2, 1 - self.turn % 2)

    with pytest.raises(FaceError, match="same person"):
        Changing(embedding(1)).enrol([IMAGE] * 5)
