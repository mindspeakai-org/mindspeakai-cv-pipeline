import numpy as np
import pytest

from cvpipeline.extract import Frame
from cvpipeline.faces import Face, FaceError, FaceReader, average, facing, identify, match
from cvpipeline.identity import STRANGER, IdentityTracker


def embedding(*direction):
    vector = np.zeros(128, np.float32)
    vector[: len(direction)] = direction
    return vector / np.linalg.norm(vector)


GALLERY = {1: np.array([embedding(1)] * 5), 2: np.array([embedding(0, 1)] * 5)}
IMAGE = np.zeros((100, 100, 3), np.uint8)


def seen_from(view):
    """A face as YuNet reports it, 40 pixels wide: box, right eye, left eye, nose, mouth, score."""
    nose = {"front": 50, "left": 58, "right": 42}[view]
    raw = np.array([30, 10, 40, 40, 42, 25, 58, 25, nose, 33, 44, 42, 56, 42, 0.9], np.float32)
    return Face(raw[:4], raw)


class FakeReader(FaceReader):
    """Sees one given face in the middle of the image, or none."""

    def __init__(self, face=None):
        self.face = face

    def find(self, bgr):
        return [] if self.face is None else [seen_from("front")]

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
    embeddings, views = FakeReader(embedding(1)).enrol([IMAGE] * 5)
    assert embeddings.shape == (5, 128) and views == ["front"] * 5
    with pytest.raises(FaceError, match="clear enough"):
        FakeReader(None).enrol([IMAGE] * 5)

    class Changing(FakeReader):
        def embed(self, bgr, face):
            self.turn = getattr(self, "turn", 0) + 1
            return embedding(self.turn % 2, 1 - self.turn % 2)

    with pytest.raises(FaceError, match="same person"):
        Changing(embedding(1)).enrol([IMAGE] * 5)


def test_a_box_without_a_face_has_none():
    """The real face detector, on a plain picture and on a box too small to look in."""
    reader = FaceReader()
    grey = np.full((240, 320, 3), 128, np.uint8)
    assert reader.face_in(grey, (40, 20, 200, 220)) == 0.0
    assert reader.face_in(grey, (40, 20, 50, 30)) == 0.0
    assert reader.face_in(grey, (300, 200, 400, 300)) == 0.0  # mostly outside the picture


def test_faces_are_enrolled_from_several_sides():
    assert [facing(seen_from(view)) for view in ("front", "left", "right")] == [
        "front",
        "left",
        "right",
    ]


class Photos(FaceReader):
    """Reads each photo, a number, as the face at that place in `faces`."""

    def __init__(self, faces):
        self.faces = faces

    def find(self, bgr):
        return [seen_from("front")]

    def embed(self, bgr, face):
        return self.faces[int(bgr)]


def test_a_photo_that_does_not_match_the_rest_is_left_out_but_two_people_are_refused():
    mostly = [embedding(1)] * 5 + [embedding(0, 0, 1)]
    embeddings, views = Photos(mostly).enrol(range(6))
    assert len(embeddings) == len(views) == 5 and (embeddings @ embedding(1) > 0.99).all()
    with pytest.raises(FaceError, match="same person"):
        Photos([embedding(1)] * 3 + [embedding(0, 1)] * 3).enrol(range(6))
    with pytest.raises(FaceError, match="same person"):
        Photos([embedding(1)] * 4 + [embedding(0, 1)] * 2).enrol(range(6))


def test_poor_looks_say_more_together_than_one_by_one():
    """Looks that are each only 0.37 alike, unlike each other in every other way."""
    looks = [embedding(0.4, *[0] * n, 1) for n in range(1, 7)]
    assert all(match(look, GALLERY)[0] is None for look in looks)
    assert match(average(looks), GALLERY)[0] == 1


def test_a_face_is_looked_for_in_a_box_and_placed_in_the_picture():
    class Finder(FaceReader):
        def __init__(self):
            pass

        def find(self, bgr, least=0):
            self.shape = bgr.shape
            return [seen_from("front")]

    finder = Finder()
    [face] = finder.find_in(np.zeros((300, 400, 3), np.uint8), (100, 50, 220, 170), 24)
    assert finder.shape == (121, 121, 3)
    assert face.box.tolist() == [130, 60, 40, 40]
    assert face.raw[4:14].tolist() == [142, 75, 158, 75, 150, 83, 144, 92, 156, 92]
    assert finder.find_in(np.zeros((300, 400, 3), np.uint8), (390, 50, 420, 170), 24) == []
