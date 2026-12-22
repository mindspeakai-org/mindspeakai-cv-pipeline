import pytest
from human import skeleton

from cvpipeline.pose import Pose
from cvpipeline.posture import (
    BENDING,
    HOLD,
    LYING,
    SITTING,
    STANDING,
    UNCLEAR_HOLD,
    UNKNOWN,
    WALKING,
    Movement,
    PostureFilter,
    classify,
    combine,
    read,
    steady,
)
from cvpipeline.scene import Detection

UPRIGHT_BOX = (100, 50, 160, 250)
SEATED_BOX = (100, 100, 250, 300)
FACING_BOX = (100, 100, 220, 300)
LYING_BOX = (100, 200, 300, 280)


def furniture(label, box):
    return Detection(57, label, box, 0.8)


def scaled(box, factor, offset=(0, 0)):
    return tuple(v * factor + offset[i % 2] for i, v in enumerate(box))


@pytest.mark.parametrize(
    ("posture", "box", "expected"),
    [
        ("standing", UPRIGHT_BOX, STANDING),
        ("sitting", SEATED_BOX, SITTING),
        ("sitting_facing", FACING_BOX, SITTING),
        ("knees_up", (100, 100, 250, 250), SITTING),
        ("lying", LYING_BOX, LYING),
        ("bending", (100, 100, 260, 260), BENDING),
        ("bending_slightly", (100, 60, 220, 260), BENDING),
        ("sitting_forward", SEATED_BOX, SITTING),
    ],
)
def test_postures_from_one_pose(posture, box, expected):
    assert classify(skeleton(box, posture), box) == expected


@pytest.mark.parametrize("factor", [0.25, 1.0, 3.0])
def test_size_and_distance_dont_matter(factor):
    for posture, box, expected in [
        ("standing", UPRIGHT_BOX, STANDING),
        ("sitting_facing", FACING_BOX, SITTING),
    ]:
        box = scaled(box, factor, (40, 7))
        assert classify(skeleton(box, posture), box) == expected


def test_not_enough_to_go_on_is_unknown():
    assert classify(None, UPRIGHT_BOX) == UNKNOWN
    pose = skeleton(UPRIGHT_BOX, "standing")
    hidden = pose.points.copy()
    hidden[[23, 24], 2] = 0.1  # no hips
    assert classify(Pose(hidden, 0), UPRIGHT_BOX) == UNKNOWN


def test_a_knee_under_a_blanket_is_no_evidence_of_sitting():
    # Lower legs hidden, knees guessed: neither sitting nor standing without furniture.
    assert classify(skeleton(SEATED_BOX, "sitting", legs=False), SEATED_BOX) == UNKNOWN


def test_hips_resting_in_a_sofa_with_the_legs_hidden_are_sitting():
    pose = skeleton(SEATED_BOX, "sitting_facing", legs=False, knees=False)
    sofa = furniture("couch", (60, 150, 400, 330))  # hips at y = 200, low in its box
    assert classify(pose, SEATED_BOX, [sofa]) == SITTING
    assert classify(pose, SEATED_BOX) == UNKNOWN
    assert classify(pose, SEATED_BOX, [furniture("dining table", sofa.bbox)]) == UNKNOWN


def test_someone_standing_behind_a_sofa_is_not_sitting_on_it():
    box = (100, 20, 160, 220)  # hips at y = 120
    behind = furniture("couch", (40, 115, 300, 300))  # its back is at hip height
    pose = skeleton(box, "standing", legs=False, knees=False)
    assert classify(pose, box, [behind]) == UNKNOWN
    # Knees seen well below the hips: standing behind it, whatever the hips look like.
    pose = skeleton(box, "standing", legs=False)
    assert classify(pose, box, [furniture("couch", (40, 60, 300, 300))]) == UNKNOWN


def test_sat_down_at_a_table_with_the_legs_hidden():
    # Stood at (100, 50)-(160, 250); now the head is 80 lower there, upright, legs hidden
    stood = UPRIGHT_BOX
    box = (95, 130, 165, 250)
    pose = skeleton(box, "standing", legs=False, knees=False)
    assert read(pose, box).posture == UNKNOWN
    sat = read(pose, box, stood=stood)
    assert (sat.posture, sat.reason) == (SITTING, "lowered")
    # Not lowered enough, gone elsewhere, or merely further away (narrower too): unknown
    for other in ((95, 90, 165, 250), (300, 130, 370, 250), (115, 130, 145, 250)):
        assert read(skeleton(other, "standing", legs=False, knees=False), other, stood=stood) == (
            read(skeleton(other, "standing", legs=False, knees=False), other)
        )
    # Knees seen well below the hips: standing behind something, however low the head
    assert read(skeleton(box, "standing", legs=False), box, stood=stood).posture == UNKNOWN


def test_lying_on_a_bed_without_a_wide_box():
    # Seen from the foot of the bed, someone lying down has a box not much wider than tall.
    box = (100, 100, 200, 190)
    points = skeleton(LYING_BOX, "lying").points.copy()
    points[:, :2] = (points[:, :2] - [100, 200]) * [0.5, 1.1] + [100, 100]
    pose = Pose(points, 0)
    assert classify(pose, box) == UNKNOWN
    assert classify(pose, box, [furniture("bed", (50, 60, 300, 260))]) == LYING


def test_a_bend_needs_straight_legs_in_view():
    box = (100, 100, 260, 260)
    # Without the lower legs, a tilted torso could be anything
    pose = skeleton(box, "bending", legs=False)
    assert read(pose, box).posture == UNKNOWN
    # Legs pointing at the camera are too short to say they are straight
    points = skeleton(box, "bending").points.copy()
    points[[25, 26, 27, 28], 1] = points[[23, 24], 1].repeat(2) + [10, 10, 25, 25]
    assert read(Pose(points, 0), box).posture != BENDING


def test_lying_along_the_floor_is_not_bending():
    # Legs along the floor point neither down nor sit level under a raised torso
    assert classify(skeleton(LYING_BOX, "lying"), LYING_BOX) == LYING
    lying = skeleton((100, 200, 300, 260), "lying")
    assert read(lying, (100, 200, 300, 260)).posture == LYING


def test_a_reading_says_why_and_on_what():
    reading = read(skeleton(UPRIGHT_BOX, "standing"), UPRIGHT_BOX)
    assert (reading.posture, reading.reason) == (STANDING, "legs")
    assert reading.evidence == pytest.approx(0.95)
    hidden = read(skeleton(SEATED_BOX, "sitting", legs=False, knees=False), SEATED_BOX)
    assert (hidden.posture, hidden.reason) == (UNKNOWN, "legs_hidden")
    sofa = furniture("couch", (60, 150, 400, 330))
    seat = read(skeleton(SEATED_BOX, "sitting_facing", legs=False, knees=False), SEATED_BOX, [sofa])
    assert (seat.posture, seat.reason) == (SITTING, "seat")
    assert seat.evidence < reading.evidence  # furniture is context, not a body seen
    assert read(None, UPRIGHT_BOX).reason == "no_pose"


def test_walking_needs_movement_and_an_upright_body():
    assert combine(STANDING, 0.6, False, UPRIGHT_BOX) == WALKING
    assert combine(UNKNOWN, 0.6, False, UPRIGHT_BOX) == WALKING
    assert combine(STANDING, 0.1, False, UPRIGHT_BOX) == STANDING
    assert combine(SITTING, 0.6, False, SEATED_BOX) == SITTING  # a chair being pushed along
    assert combine(STANDING, 0.2, True, UPRIGHT_BOX) == WALKING  # slowing down, still walking
    assert combine(STANDING, None, False, UPRIGHT_BOX) == STANDING
    assert combine(UNKNOWN, 0.6, False, LYING_BOX) == UNKNOWN


def test_speed_is_in_body_heights_a_second():
    movement = Movement()
    for i in range(11):
        t = i / 10
        movement.add(t, (100 + 100 * t, 50, 160 + 100 * t, 250))  # 0.5 heights a second
    assert movement.speed() == pytest.approx(0.5, abs=0.01)
    movement.clear()
    assert movement.speed() is None


def test_a_moving_camera_is_not_walking():
    movement = Movement()
    for i in range(11):
        t = i / 10
        shift = 100 * t  # the camera turns: the person and the picture move together
        movement.add(t, (100 + shift, 50, 160 + shift, 250), camera=(shift, 0))
    assert movement.speed() == pytest.approx(0.0, abs=1e-6)


def run(posture_filter, guesses, fps=10, steady_from=None):
    """Feed guesses at `fps`, every frame with a fresh pose. Returns the changes."""
    changes = []
    for i, guess in enumerate(guesses):
        now = i / fps
        held = steady_from is not None and now >= steady_from
        changed = posture_filter.update(now, guess, True, held)
        if changed is not None:
            changes.append((round(now, 2), posture_filter.state, round(changed, 2)))
    return changes


def test_a_new_posture_must_last_and_then_dates_from_when_it_began():
    changes = run(PostureFilter(0), [STANDING] * 10 + [SITTING] * 20)
    assert changes[0] == (HOLD, STANDING, 0.0)
    assert changes[1] == (1.0 + HOLD, SITTING, 1.0)


def test_flickers_are_ignored():
    guesses = [SITTING] * 20 + [STANDING, STANDING, SITTING] * 5
    changes = run(PostureFilter(0), guesses)
    assert [state for _, state, _ in changes] == [SITTING]


def test_one_pose_is_not_enough():
    posture_filter = PostureFilter(0)
    for i in range(20):
        posture_filter.update(i / 10, SITTING, i == 0)  # one pose, then the same one reused
    assert posture_filter.state == UNKNOWN


def test_a_short_unclear_spell_keeps_the_posture_and_a_long_one_does_not():
    short = [SITTING] * 10 + [UNKNOWN] * 20 + [SITTING] * 10
    assert [s for _, s, _ in run(PostureFilter(0), short)] == [SITTING]
    long = [SITTING] * 10 + [UNKNOWN] * 40
    changes = run(PostureFilter(0), long)
    assert changes[-1] == (1.0 + UNCLEAR_HOLD, UNKNOWN, 1.0)


def test_a_steady_body_keeps_its_posture_through_unclear_poses():
    guesses = [SITTING] * 10 + [UNKNOWN] * 100
    assert [s for _, s, _ in run(PostureFilter(0), guesses, steady_from=0.9)] == [SITTING]


def test_steady_means_the_same_shape_in_the_same_place():
    anchor = (100, 100, 200, 300)
    assert steady(anchor, (105, 110, 205, 300))
    assert not steady(anchor, (100, 0, 200, 300))  # stood up: half as tall again
    assert not steady(anchor, (100, 180, 200, 300))  # sat down behind something
    assert not steady(anchor, (180, 100, 280, 300))  # walked away
    assert not steady(None, anchor)


def test_standing_and_walking_seen_by_turns_count_as_upright_time():
    # Moving at about walking pace: each pose is read as one or the other
    f = PostureFilter(0.0, SITTING)
    guesses = [STANDING, WALKING, STANDING, WALKING, WALKING, STANDING, WALKING]
    changes = [f.update(0.2 * i, guess, True) for i, guess in enumerate(guesses)]
    assert changes[3] == 0.0 and f.state == WALKING  # the last seen, dated from the first
    # From standing: walking seen on every other pose is believed after the same wait
    f = PostureFilter(0.0, STANDING)
    for i in range(6):
        f.update(0.2 * i, WALKING if i % 2 else STANDING, True)
    assert f.state == WALKING and f.since == 0.2
    # but one stray walking pose isn't kept to be added to a later one
    f = PostureFilter(0.0, STANDING)
    f.update(0.0, WALKING, True)
    for i in range(1, 10):
        f.update(0.2 * i, STANDING, True)
    f.update(2.0, WALKING, True)
    assert f.state == STANDING
    # Anything else seen in between starts the wait again
    f = PostureFilter(0.0, SITTING)
    for i, guess in enumerate([STANDING, LYING, WALKING, STANDING]):
        f.update(0.2 * i, guess, True)
    assert f.state == SITTING
