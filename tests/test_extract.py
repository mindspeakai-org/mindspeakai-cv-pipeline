import numpy as np

from cvpipeline.extract import assign_hands, count_people
from cvpipeline.landmarks import LEFT, RIGHT


def make_pose(x=0.5):
    """A person facing the camera: their left side is on the right of the image."""
    pose = np.zeros((33, 4))
    pose[:, :2] = [x, 0.5]
    pose[11, :2], pose[12, :2] = [x + 0.1, 0.4], [x - 0.1, 0.4]
    pose[15, :2], pose[16, :2] = [x + 0.15, 0.7], [x - 0.15, 0.7]
    return pose


def make_hand(x, y):
    return np.full((21, 3), [x, y, 0.0])


def test_hands_match_the_nearest_wrist():
    hands = assign_hands(make_pose(), [make_hand(0.36, 0.7), make_hand(0.64, 0.7)], 1.0)
    assert np.isclose(hands[LEFT, 0, 0], 0.64)
    assert np.isclose(hands[RIGHT, 0, 0], 0.36)


def test_one_hand_is_used_once():
    hands = assign_hands(make_pose(), [make_hand(0.4, 0.7)], 1.0)
    assert np.isnan(hands[LEFT]).all()
    assert not np.isnan(hands[RIGHT]).any()


def test_someone_elses_hand_is_ignored():
    assert np.isnan(assign_hands(make_pose(0.2), [make_hand(0.95, 0.7)], 1.0)).all()


def test_no_pose_means_no_hands():
    pose = np.full((33, 4), np.nan)
    assert np.isnan(assign_hands(pose, [make_hand(0.4, 0.7)], 1.0)).all()


def test_duplicate_detections_count_once():
    assert count_people([make_pose(0.3), make_pose(0.31)]) == 1
    assert count_people([make_pose(0.3), make_pose(0.8)]) == 2
