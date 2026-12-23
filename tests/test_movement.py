"""How somebody moves, as numbers, from made-up bodies whose movement is known."""

import numpy as np
import pytest
from acting import MOUTH, SCALE, Person, path
from movement import person

from cvpipeline import movement_model
from cvpipeline.movement import (
    LEARNED,
    LONGEST_LEARNED,
    MISSING,
    NAMES,
    UPPER,
    WINDOWS,
    body_scale,
    describe,
    measure,
    rows,
    swings,
    visits,
)  # fmt: skip

LAP, LIPS = (45, 120), (8, MOUTH[1])  # of the left hand, from the shoulders


def moving(hand, seconds=4.0, fps=10, size=1.0, at=(480, 200), **more):
    """Someone's points while their left hand goes where `hand(t)` says, `size` times as large."""
    count = round(seconds * fps(0) if callable(fps) else seconds * fps)
    times = more.pop("times", np.arange(count + 1) / (fps if not callable(fps) else 10))
    found = []
    for t in times:
        points = Person(at, left=tuple(np.add(at, hand(t))), **more).pose(t).points[:UPPER].copy()
        points[:, :2] *= size
        found.append((float(t), points))
    return found


def lift(t):
    """Down for a second, up to the mouth in one, there for one, and down again."""
    return path(t, (1, LAP), (2, LIPS), (3, LIPS), (4, LAP))


def told(points, clock=None, scale=SCALE):
    clock = points[-1][0] if clock is None else clock
    found = describe(measure(points, clock, scale))
    return dict(zip(NAMES, found.values, strict=True)), found


def test_a_hand_that_comes_to_the_mouth():
    still = measure(moving(lambda t: LAP, 2), 2.0, SCALE)
    up = measure(moving(lift, 3), 3.0, SCALE)
    assert still.of("left", "to_mouth", 0.5)[-1] == pytest.approx(1.83, abs=0.05)
    assert up.of("left", "to_mouth", 0.5)[-1] < 0.1
    # The elbow bends, the hand rises, and it was fast while it did
    assert up.of("left", "elbow", 0.5)[-1] < still.of("left", "elbow", 0.5)[-1]
    rising = up.of("left", "rising", 2.0)
    assert np.nanmax(rising) > 1.5 and abs(rising[-1]) < 0.1
    assert np.nanmax(up.of("left", "speed", 2.0)) > 1.5
    assert np.nanmax(up.of("left", "acceleration", 2.0)) > 1.5
    # and the other did nothing
    assert np.nanmax(up.of("right", "speed", 2.0)) < 0.01


def test_the_hands_are_told_apart():
    _, left = told(moving(lift, 3))
    at = (480, 200)
    mirrored = [
        (t, Person(at, right=(480 - lift(t)[0], 200 + lift(t)[1])).pose(t).points[:UPPER])
        for t in np.arange(31) / 10
    ]
    _, right = told(mirrored)
    assert (left.hand, right.hand) == ("left", "right")
    # The same movement with the other hand is the same but for which it was
    same = [i for i, name in enumerate(NAMES) if name != "near_is_left"]
    assert left.values[same] == pytest.approx(right.values[same], abs=0.02)


@pytest.mark.parametrize("size", [0.4, 2.5])
def test_the_distance_to_the_camera_does_not_matter(size):
    _, near = told(moving(lift, 3))
    points = moving(lift, 3, size=size)
    scale = body_scale(points[-1][1], 405 * size)  # the height of the box round them
    assert scale == pytest.approx(size * SCALE, rel=0.01)
    _, far = told(points, scale=scale)
    assert far.values == pytest.approx(near.values, abs=0.03)


def test_nor_does_walking_through_the_picture():
    walking = []
    for t, points in moving(lift, 3):
        points[:, 0] += 60 * t
        walking.append((t, points))
    still, _ = told(moving(lift, 3))
    going, _ = told(walking)
    for name in ("near_to_mouth_least_1", "near_elbow_mean_1", "near_speed_most_2"):
        assert going[name] == pytest.approx(still[name], abs=0.02)
    assert going["body_speed_mean_1"] == pytest.approx(60 / SCALE, abs=0.02)


@pytest.mark.parametrize("fps", [6, 15, 30])
def test_the_frame_rate_does_not_matter(fps):
    even, _ = told(moving(lift, 3))
    other, _ = told(moving(lift, 3, fps=fps))
    for name in ("near_to_mouth_mean_1", "near_elbow_least_2", "near_seen_2", "near_speed_mean_2"):
        assert other[name] == pytest.approx(even[name], abs=0.12), name


def test_nor_do_uneven_moments():
    times = np.sort(np.random.default_rng(0).uniform(0, 3, 24))
    uneven, _ = told(moving(lift, times=np.append(times, 3.0)))
    even, _ = told(moving(lift, 3))
    for name in ("near_to_mouth_mean_1", "near_elbow_least_2", "near_seen_2"):
        assert uneven[name] == pytest.approx(even[name], abs=0.12), name


def test_only_what_was_seen_up_to_then_is_used():
    whole = moving(lift, 4)
    assert (told(whole, clock=2.0)[1].values == told(whole[:21], clock=2.0)[1].values).all()


def test_what_is_not_seen_is_missing_and_never_at_zero():
    points = moving(lift, 3, hidden=(15, 17, 19))
    signals = measure(points, 3.0, SCALE)
    assert np.isnan(signals.of("left", "to_mouth", 3.0)).all()
    values, found = told(points)
    assert values["other_to_mouth_mean_1"] == MISSING and values["other_seen_1"] == 0
    assert found.hand == "right"  # the one that was seen
    nobody = moving(lift, 3, hidden=tuple(range(33)))
    assert told(nobody)[1].hand is None and told(nobody)[1].seen == 0
    assert (measure([], 1.0, SCALE).hands != measure([], 1.0, SCALE).hands).all()  # all missing


def test_a_short_gap_is_bridged_and_a_long_one_is_not():
    points = moving(lambda t: LAP, 4)

    def without(since, until):
        kept = [(t, p) for t, p in points if not since < t < until]
        return measure(kept, 4.0, SCALE).of("left", "to_mouth", 4.0)

    assert np.isfinite(without(1.95, 2.35)).all()
    assert np.isnan(without(1.45, 2.95)).sum() >= 10
    values, _ = told([(t, p) for t, p in points if not 2.45 < t < 3.95])
    assert values["near_seen_2"] == pytest.approx(0.3, abs=0.1)
    # Seen last too long ago to be there still
    assert np.isnan(measure(points[:-6], 4.0, SCALE).of("left", "to_mouth", 0.5)[-1])


def test_going_to_and_fro_is_counted():
    comb = moving(lambda t: (30, -60 + 25 * np.sin(2 * np.pi * t)), 4)
    values, _ = told(comb)
    assert 7 <= values["near_swings_4"] <= 8
    assert told(moving(lambda t: LAP, 4))[0]["near_swings_4"] == 0
    assert swings(np.array([0, 1, 0, 1, 0.95, 1]), 0.12) == 2
    assert swings(np.full(5, np.nan)) == 0
    # and coming to the mouth again and again
    bites = moving(lambda t: path(t % 2, (0, LAP), (0.8, LIPS), (1.2, LIPS), (2, LAP)), 8)
    assert told(bites)[0]["near_visits_8"] == 4
    assert visits(np.array([0.3, 0.7, 0.3, 1.2, 0.3])) == 2


def test_memory_is_bounded():
    long = moving(lambda t: LAP, 60)
    signals = measure(long, 60.0, SCALE)
    assert signals.hands.shape[1] == len(signals.body) == 80 and signals.known == WINDOWS[-1]
    recent = [(t, p) for t, p in long if t >= 50]
    assert (told(long)[1].values == told(recent)[1].values).all()


def test_models_learn_from_two_seconds_at_most():
    found = told(moving(lift, 3))[1]
    assert len(found.learned) == len(LEARNED) < len(NAMES) == len(found.values)
    longer = moving(lift, 3)
    longer = [(t - 5, moving(lambda t: LIPS, 0)[0][1]) for t in np.arange(50) / 10] + longer
    assert (told(longer)[1].learned == pytest.approx(found.learned, abs=0.02))  # fmt: skip
    assert LONGEST_LEARNED == 2.0


def test_a_recorded_clip_is_measured_as_monitoring_would_have():
    clip = person("comb", seconds=5, seed=3)
    found = rows(clip)
    assert found.shape == (8, len(LEARNED))  # from the first second on, every half second
    assert len(rows(clip, first=2.0)) == 6 and len(rows(person(seconds=0.8))) == 0
    unseen = person("comb", seconds=3)
    unseen.pose[:] = np.nan
    assert len(rows(unseen)) == 0


def test_the_shipped_forest():
    forest = movement_model.shipped()
    shares = forest.shares(told(moving(lift, 3))[1])
    assert sum(shares.values()) == pytest.approx(1, abs=1e-4)
    assert set(shares) == {"hand_to_mouth", "combing_hair", "waving", "other"}
    # A hand at the mouth looks more like one than a hand in the lap does
    idle = forest.shares(told(moving(lambda t: LAP, 3))[1])
    assert shares["hand_to_mouth"] > idle["hand_to_mouth"]
    again = movement_model.MovementModel.from_dict(forest.to_dict())
    assert again.shares(told(moving(lift, 3))[1]) == pytest.approx(shares, abs=1e-3)
    with pytest.raises(ValueError, match="other features"):
        movement_model.MovementModel.from_dict({**forest.to_dict(), "features": ["height"]})
