import pytest

from cvpipeline.scene import Detection
from cvpipeline.tracking import (
    CONFIRM_HITS,
    CONFIRMED,
    ENDED,
    LOST,
    LOST_SECONDS,
    TENTATIVE,
    Tracker,
)


def person(x, y=100, width=60, height=180, confidence=0.9):
    return Detection(0, "person", (round(x), y, round(x) + width, y + height), confidence)


def follow(tracker, times, boxes_at):
    """Run frames at the given times. Returns {time: {track_id: (state, observed, box)}}."""
    seen = {}
    for now in times:
        people, weak = boxes_at(now)
        tracker.update(now, people, weak)
        seen[now] = {t.track_id: (t.state, t.observed, t.box) for t in tracker.tracks}
    return seen


def frames(start, end, fps=10):
    return [round(start + i / fps, 3) for i in range(round((end - start) * fps))]


def test_one_person_is_confirmed_and_keeps_their_number():
    tracker = Tracker()
    seen = follow(tracker, frames(0, 5), lambda t: ([person(100 + 20 * t)], []))
    states = [list(tracks.values())[0][0] for tracks in seen.values()]
    assert states[: CONFIRM_HITS - 1] == [TENTATIVE] * (CONFIRM_HITS - 1)
    assert set(states[CONFIRM_HITS - 1 :]) == {CONFIRMED}
    assert {id for tracks in seen.values() for id in tracks} == {1}


def test_a_single_wrong_box_never_becomes_a_person():
    tracker = Tracker()
    seen = follow(tracker, frames(0, 2), lambda t: ([person(300)] if t == 0.5 else [], []))
    assert all(not tracks or tracks[1][0] == TENTATIVE for tracks in seen.values())
    assert tracker.tracks == []


def test_several_people_are_followed_independently():
    tracker = Tracker()
    seen = follow(
        tracker,
        frames(0, 4),
        lambda t: ([person(50 + 10 * t), person(250, 120), person(450 - 15 * t, 90)], []),
    )
    last = seen[max(seen)]
    assert sorted(last) == [1, 2, 3] and {state for state, _, _ in last.values()} == {CONFIRMED}
    assert last[1][2][0] == pytest.approx(50 + 10 * 3.9, abs=1)  # each kept their own box
    assert last[3][2][0] == pytest.approx(450 - 15 * 3.9, abs=1)


def test_a_short_miss_is_bridged_by_a_prediction():
    tracker = Tracker()
    missing = (2.0, 3.0)
    seen = follow(
        tracker,
        frames(0, 5),
        lambda t: ([] if missing[0] <= t < missing[1] else [person(100 + 20 * t)], []),
    )
    assert {id for tracks in seen.values() for id in tracks} == {1}
    state, observed, box = seen[2.5][1]
    assert state == LOST and not observed  # a prediction, marked as one
    assert 100 + 20 * 2.0 <= box[0] <= 100 + 20 * 2.6  # moving on, slowing down
    assert seen[3.0][1][:2] == (CONFIRMED, True)


def test_a_long_absence_ends_the_track_and_a_return_gets_a_new_number():
    tracker = Tracker()
    gone = (1.0, 1.0 + LOST_SECONDS + 1)
    seen = follow(
        tracker,
        frames(0, 8),
        lambda t: ([] if gone[0] <= t < gone[1] else [person(100)], []),
    )
    assert seen[gone[1] - 0.1] == {}
    assert list(seen[max(seen)]) == [2]


def test_a_stationary_person_keeps_one_track():
    tracker = Tracker()
    seen = follow(tracker, frames(0, 60, fps=5), lambda t: ([person(200)], []))
    assert {id for tracks in seen.values() for id in tracks} == {1}
    assert seen[max(seen)][1] == (CONFIRMED, True, (200, 100, 260, 280))


def test_people_crossing_keep_their_own_numbers():
    # Two people walk past each other; where they overlap the detector reports one box.
    def boxes(t):
        left, right = person(100 + 60 * t), person(500 - 60 * t, y=104)
        if abs(left.bbox[0] - right.bbox[0]) < 40:
            return [left], []
        return [left, right], []

    tracker = Tracker()
    seen = follow(tracker, frames(0, 6), boxes)
    last = seen[max(seen)]
    assert sorted(last) == [1, 2]
    assert last[1][2][0] > last[2][2][0]  # the one who started on the left is now on the right


def test_weak_boxes_continue_a_track_but_never_start_one():
    tracker = Tracker()
    half_hidden = person(200, confidence=0.2)

    def boxes(t):
        if t < 1:
            return [person(200)], []
        return [], [half_hidden, person(450, confidence=0.2)]

    seen = follow(tracker, frames(0, 3), boxes)
    assert seen[max(seen)] == {1: (CONFIRMED, True, half_hidden.bbox)}


def test_part_of_someone_is_not_a_second_person():
    tracker = Tracker()
    seen = follow(
        tracker,
        frames(0, 3),
        lambda t: ([person(200), Detection(0, "person", (205, 105, 255, 200), 0.5)], []),
    )
    assert {id for tracks in seen.values() for id in tracks} == {1}


@pytest.mark.parametrize("seed", range(3))
def test_uneven_frame_rates_and_dropped_frames(seed):
    import random

    generator = random.Random(seed)
    times, now = [], 0.0
    while now < 10:
        times.append(round(now, 3))
        now += generator.choice([0.07, 0.1, 0.2, 0.5, 1.0])  # 15 to 1 frames a second
    tracker = Tracker()
    seen = follow(tracker, times, lambda t: ([person(50 + 30 * t), person(500 - 25 * t)], []))
    assert {id for tracks in seen.values() for id in tracks} == {1, 2}


def test_tracks_paused_by_a_gap_are_found_where_they_were():
    tracker = Tracker()
    follow(tracker, frames(0, 2), lambda t: ([person(100 + 50 * t)], []))
    tracker.interrupt()
    assert [(t.state, t.observed) for t in tracker.tracks] == [(LOST, False)]
    # The same clock carries on after the gap: the person is matched where they were.
    tracker.update(2.0, [person(200)])
    assert [(t.track_id, t.state, t.observed) for t in tracker.tracks] == [(1, CONFIRMED, True)]


def test_numbers_are_never_reused():
    tracker = Tracker()
    follow(tracker, frames(0, 1), lambda t: ([person(100)], []))
    ended = tracker.end_all()
    assert [t.state for t in ended] == [ENDED] and tracker.tracks == []
    follow(tracker, frames(1, 2), lambda t: ([person(100)], []))
    assert [t.track_id for t in tracker.tracks] == [2]


def test_time_never_goes_backwards():
    tracker = Tracker()
    tracker.update(5.0, [person(100)])
    tracker.update(4.0, [person(102)])  # a late frame is taken as happening now
    assert tracker.tracks[0].last_seen == 5.0
