from types import SimpleNamespace

import numpy as np
import pytest
from human import skeleton

from cvpipeline.pose import MARGIN, MAX_PEOPLE, MIN_HEIGHT, PoseEstimator, belongs


class FakeLandmarker:
    """Answers with points given as fractions of the picture it is shown."""

    def __init__(self, points=None):
        self.points = points  # (33, 3) in the crop's fractions, or None for nobody
        self.calls = []  # (width, height, timestamp)
        self.closed = False

    def detect_for_video(self, image, timestamp):
        frame = image.numpy_view()
        self.calls.append((frame.shape[1], frame.shape[0], timestamp))
        if self.points is None or frame.shape[:2] == (32, 32):
            return SimpleNamespace(pose_landmarks=[])
        marks = [SimpleNamespace(x=x, y=y, visibility=v) for x, y, v in self.points]
        return SimpleNamespace(pose_landmarks=[marks])

    def close(self):
        self.closed = True


def upright(fractions_of=(0.0, 0.0, 1.0, 1.0)):
    """A standing skeleton filling part of a crop, as fractions of it."""
    return skeleton(fractions_of, "standing").points


def estimator(points):
    made = []

    def create():
        made.append(FakeLandmarker(points))
        return made[-1]

    return PoseEstimator(create), made


FRAME = np.zeros((480, 640, 3), np.uint8)


def test_points_come_back_in_frame_pixels():
    margin = MARGIN / (1 + 2 * MARGIN)  # where the box sits inside its enlarged crop
    poses, made = estimator(upright((margin, margin, 1 - margin, 1 - margin)))
    box = (200.0, 100.0, 300.0, 400.0)
    pose = poses.estimate(FRAME, "a", box, 1000)
    expected = skeleton(box, "standing").points
    placed = expected[:, 2] > 0
    assert np.allclose(pose.points[placed, :2], expected[placed, :2], atol=1.5)
    assert np.allclose(pose.points[:, 2], expected[:, 2])
    assert pose.time == 1.0
    width, height, _ = made[0].calls[0]
    assert (width, height) == (131, 391)  # the box with MARGIN on each side


def test_crops_are_cut_at_the_edges_of_the_frame():
    poses, made = estimator(upright())
    box = (580.0, 300.0, 640.0, 480.0)
    pose = poses.estimate(FRAME, "a", box, 0)
    width, height, _ = made[0].calls[0]
    assert (width, height) == (69, 207)  # the margin is cut off at the frame's right and bottom
    assert 580 - 9 <= pose.points[:, 0].min() and pose.points[:, 0].max() <= 640
    assert 300 - 27 <= pose.points[:, 1].min() and pose.points[:, 1].max() <= 480


def test_too_small_or_unseen_people_have_no_pose():
    poses, made = estimator(None)
    assert poses.estimate(FRAME, "a", (10, 10, 40, 10 + MIN_HEIGHT - 1), 0) is None
    assert made == []  # not even tried
    assert poses.estimate(FRAME, "a", (10, 10, 60, 200), 0) is None  # tried, found nobody


def test_a_pose_on_someone_else_is_thrown_away():
    # The crop of a seated person mostly shows the person standing beside them.
    poses, made = estimator(upright((0.55, 0.0, 1.0, 1.0)))
    mine = (100.0, 100.0, 300.0, 400.0)
    theirs = (230.0, 80.0, 330.0, 420.0)
    assert poses.estimate(FRAME, "a", mine, 0, others=[theirs]) is None
    # Their landmarker starts afresh next time instead of following the wrong body.
    assert made[0].calls[-1][:2] == (32, 32)


def test_belongs():
    box = (100, 100, 200, 400)
    points = skeleton(box, "standing").points
    assert belongs(points, box)
    assert not belongs(points, (300, 100, 400, 400))  # nowhere near
    assert not belongs(points, box, others=[(120, 150, 180, 260)])  # more central to another
    assert belongs(points, box, others=[(180, 100, 300, 400)])  # beside them
    few = points.copy()
    few[:, 2] = 0.0
    few[[11, 12, 23], 2] = 1.0
    assert not belongs(few, box)  # too little seen


def test_each_person_has_their_own_landmarker_and_times_only_go_up():
    poses, made = estimator(upright())
    box = (100.0, 100.0, 200.0, 400.0)
    for key in range(MAX_PEOPLE):
        poses.estimate(FRAME, key, box, 500)
    assert len(made) == MAX_PEOPLE
    assert poses.estimate(FRAME, "one too many", box, 500) is None
    poses.estimate(FRAME, 0, box, 400)  # an earlier time after a gap is moved on
    stamps = [stamp for _, _, stamp in made[0].calls]
    assert stamps == sorted(set(stamps))


def test_a_released_landmarker_forgets_its_person_and_is_reused():
    poses, made = estimator(upright())
    box = (100.0, 100.0, 200.0, 400.0)
    poses.estimate(FRAME, "a", box, 0)
    poses.release("a")
    assert made[0].calls[-1][:2] == (32, 32)  # shown nobody, so it starts afresh
    poses.estimate(FRAME, "b", box, 100)
    assert len(made) == 1
    poses.close()
    assert made[0].closed


@pytest.mark.parametrize("warm", [0, 2])
def test_landmarkers_can_be_made_before_they_are_needed(warm):
    made = []
    PoseEstimator(lambda: made.append(FakeLandmarker()) or made[-1], warm=warm)
    assert len(made) == warm


class FakeStill:
    """Looks afresh at each picture; finds a standing body only in pictures turned clockwise,
    which it tells apart by a white stripe that the clockwise turn moves to the top."""

    def __init__(self, points):
        self.points, self.shown = points, []

    def detect(self, image):
        frame = image.numpy_view()
        self.shown.append(frame.shape[:2])
        if frame[:2].mean() < 200:
            return SimpleNamespace(pose_landmarks=[])
        marks = [SimpleNamespace(x=x, y=y, visibility=v) for x, y, v in self.points]
        return SimpleNamespace(pose_landmarks=[marks])

    def close(self):
        pass


def test_someone_lying_across_the_picture_is_read_turned():
    frame = FRAME.copy()
    box = (100.0, 200.0, 400.0, 300.0)  # three times wider than tall
    left = int(box[0] - MARGIN * 300)
    frame[:, left : left + 3] = 255  # the crop's left edge: the top, once turned clockwise
    still = FakeStill(upright((0.2, 0.05, 0.8, 0.95)))
    poses = PoseEstimator(lambda: FakeLandmarker(None), still=lambda: still)
    pose = poses.estimate(frame, "a", box, 1000)
    assert pose is not None
    assert len(still.shown) == 2 and still.shown[0][0] > still.shown[0][1]  # turned upright
    nose, hips = pose.points[0], pose.points[[23, 24]].mean(axis=0)
    assert nose[0] < hips[0]  # the turned picture's top is the box's left
    assert box[1] <= nose[1] <= box[3] and box[0] - 50 <= nose[0] <= box[2]


def test_an_upright_box_is_never_turned():
    still = FakeStill(upright())
    poses = PoseEstimator(lambda: FakeLandmarker(None), still=lambda: still)
    assert poses.estimate(FRAME, "a", (200.0, 100.0, 300.0, 400.0), 1000) is None
    assert still.shown == []
