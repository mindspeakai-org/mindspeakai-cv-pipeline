import numpy as np
import pytest

from cvpipeline.landmarks import ClipLandmarks
from cvpipeline.quality import check


@pytest.fixture
def clip():
    frames = 90
    pose = np.full((frames, 33, 4), 0.5, dtype=np.float32)
    pose[..., 3] = 0.99
    return ClipLandmarks(
        fps=30,
        width=640,
        height=480,
        pose=pose,
        pose_world=np.zeros((frames, 33, 3), dtype=np.float32),
        hands=np.full((frames, 2, 21, 3), 0.5, dtype=np.float32),
        people=np.ones(frames, dtype=np.int16),
    )


def test_good_clip(clip):
    assert check(clip).ok


def test_missing_person(clip):
    clip.pose[:30] = np.nan
    assert check(clip).problems == ["The person isn't visible for the whole clip"]


def test_one_visible_hand_is_enough(clip):
    clip.pose[:, 15, 1] = 1.4
    assert check(clip).ok


def test_hands_out_of_view_only_matter_for_actions(clip):
    clip.pose[:, [15, 16], 1] = 1.4
    assert not check(clip).ok
    assert check(clip, needs_hands=False).ok


def test_hidden_fingers_are_fine(clip):
    clip.hands[:] = np.nan
    assert check(clip).ok


def test_second_person(clip):
    clip.people[:20] = 2
    assert check(clip).problems == ["More than one person is in view"]


def test_short_clip(clip):
    clip.pose, clip.hands, clip.people = clip.pose[:15], clip.hands[:15], clip.people[:15]
    assert check(clip).problems == ["The clip is too short"]


def test_save_and_load(clip, tmp_path):
    clip.hands[0] = np.nan
    clip.save(tmp_path / "clip.npz")
    loaded = ClipLandmarks.load(tmp_path / "clip.npz")
    assert loaded.frames == clip.frames and loaded.fps == 30
    np.testing.assert_array_equal(loaded.hands, clip.hands)
