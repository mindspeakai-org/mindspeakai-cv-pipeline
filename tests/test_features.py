import numpy as np
from movement import person

from cvpipeline.features import Track, latest, windows


def features(**options):
    return windows(Track.from_clip(person(**options)))


def test_window_count():
    assert len(features(seconds=5)) == 6
    assert len(features(seconds=1.7)) == 1
    assert len(features(seconds=1.0)) == 0


def test_distance_and_position_do_not_matter():
    near = features(size=0.3, at=(0.9, 0.5))
    far = features(size=0.12, at=(0.4, 0.6))
    np.testing.assert_allclose(near, far, atol=0.02)


def test_image_shape_does_not_matter():
    np.testing.assert_allclose(features(aspect=16 / 9), features(aspect=4 / 3), atol=0.02)


def test_frame_rate_barely_matters():
    # Noise differs between the two, so compare movement against a different movement.
    fast, slow = features(fps=30).mean(axis=0), features(fps=14).mean(axis=0)
    other = features(move="brush_teeth").mean(axis=0)
    assert np.linalg.norm(fast - slow) < 0.2 * np.linalg.norm(fast - other)


def test_hidden_body_gives_nothing():
    clip = person()
    clip.pose[:] = np.nan
    assert len(windows(Track.from_clip(clip))) == 0


def test_never_produces_nan():
    clip = person()
    clip.pose[20:30] = np.nan
    clip.pose[:, 16, 3] = 0.1  # the moving wrist is hidden throughout
    result = windows(Track.from_clip(clip))
    assert len(result) and np.isfinite(result).all()


def test_latest_matches_the_last_window():
    track = Track.from_clip(person(seconds=2))
    np.testing.assert_allclose(latest(track), windows(track)[0], atol=0.02)
