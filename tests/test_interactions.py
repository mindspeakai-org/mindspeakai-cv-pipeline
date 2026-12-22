"""What people do with things, from made-up bodies and boxes (`acting`): nothing here says how
well it works on real video."""

import numpy as np
import pytest
from acting import IMAGE, SCALE, Person, Stage, path, thing

from cvpipeline.hands import Hand

TABLE = (620, 330)  # where the bottle stands; the person's shoulders are at (480, 200)
LAP = (525, 320)  # their left hand's place in it
AT_MOUTH = (492, 195)  # the bottle's middle, its top just above the mouth at (480, 160)


def bottle(centre, **more):
    return thing("bottle", centre, **more)


def grip(hand):
    """A bottle in a hand: its middle is a little above it."""
    return (hand[0], hand[1] - 5)


def drink(t):
    """The main demonstration at the table: reach, pick up, drink, put back. The left hand."""
    hand = path(
        t, (0, LAP), (2, LAP), (2.8, TABLE), (3.2, TABLE), (4.4, AT_MOUTH), (6.4, AT_MOUTH),
        (7.6, TABLE), (8.0, TABLE), (8.8, LAP),
    )  # fmt: skip
    return hand, grip(hand) if 3.2 <= t <= 7.6 else grip(TABLE)


def one(hand_at):
    return lambda t: Person(left=hand_at(t))


def test_reach_pick_up_drink_and_put_back():
    stage = Stage().play(11, one(lambda t: drink(t)[0]), lambda t: [bottle(drink(t)[1])])
    assert stage.kinds == [
        "reached", "picked_up", "drinking_started", "drinking_finished", "placed_down",
    ]  # fmt: skip
    times = {n.kind: n.at for n in stage.notes}
    assert times["reached"] == pytest.approx(2.6, abs=0.4)
    assert times["picked_up"] == pytest.approx(3.2, abs=0.4)
    assert times["drinking_started"] == pytest.approx(4.2, abs=0.4)
    assert times["drinking_finished"] == pytest.approx(6.6, abs=0.4)
    assert times["placed_down"] == pytest.approx(7.7, abs=0.5)
    for note in stage.notes[1:]:
        assert (note.track_id, note.item, note.hand) == (1, "bottle_01", "left")
        assert note.quality == "strong", note
    holding, drinking = stage.done("holding"), stage.done("drinking")
    assert len(holding) == len(drinking) == 1
    assert holding[0].since < drinking[0].since < drinking[0].until < holding[0].until
    assert stage.told.doings(1) == []
    assert [r["relation"] for r in stage.told.relationships()] == ["near"]


@pytest.mark.parametrize("fps", [6, 10, 25, lambda t: 5 if int(t) % 2 else 20])
def test_the_frame_rate_does_not_matter(fps):
    stage = Stage().play(11, one(lambda t: drink(t)[0]), lambda t: [bottle(drink(t)[1])], fps)
    assert stage.kinds == [
        "reached", "picked_up", "drinking_started", "drinking_finished", "placed_down",
    ]  # fmt: skip


def test_reaching_without_picking_up():
    def hand(t):
        return path(t, (0, LAP), (2, LAP), (2.8, (605, 335)), (3.6, (605, 335)), (4.4, LAP))

    stage = Stage().play(7, one(hand), lambda t: [bottle(TABLE)])
    assert stage.kinds == ["reached"]
    assert stage.note("reached").at == pytest.approx(2.6, abs=0.4)
    names = [r[3] for r in stage.relations]
    assert "reaching" in names and "possible_contact" in names and "holding" not in names
    assert stage.ended == []


def test_a_hand_passing_in_front_of_a_bottle_does_not_hold_it():
    def hand(t):
        return path(t, (0, LAP), (1.5, LAP), (3.0, (760, 330)), (4.5, LAP))

    stage = Stage().play(7, one(hand), lambda t: [bottle(TABLE)])
    assert "picked_up" not in stage.kinds and "holding" not in stage.kinds


def test_a_resting_hand_beside_a_bottle_neither_reaches_nor_holds():
    stage = Stage().play(8, one(lambda t: (600, 340)), lambda t: [bottle(TABLE)])
    assert stage.kinds == [] and stage.ended == []


def test_walking_up_to_a_bottle_is_not_reaching_for_it():
    """The hand comes nearer because the whole body does."""

    def person(t):
        at = path(t, (0, (250, 200)), (1, (250, 200)), (3, (560, 200)))
        return Person(at, walking=1 < t < 3)

    stage = Stage().play(6, person, lambda t: [bottle(TABLE)])
    assert stage.kinds == []


def hold_without_drinking(t):
    hand = path(
        t, (0, LAP), (1.5, LAP), (2.3, TABLE), (2.6, TABLE), (3.6, (600, 240)), (8, (590, 240))
    )
    return hand, grip(hand) if t >= 2.6 else grip(TABLE)


def test_holding_without_drinking():
    stage = Stage().play(
        8, one(lambda t: hold_without_drinking(t)[0]),
        lambda t: [bottle(hold_without_drinking(t)[1])],
    )  # fmt: skip
    assert stage.kinds == ["reached", "picked_up"]
    assert [d.kind for d in stage.told.doings(1)] == ["holding"]
    assert stage.told.holder(stage.item("bottle_01"))[1].side == "left"


@pytest.mark.parametrize(
    "where",
    [
        (570, 175),  # held up beside the face
        (490, 265),  # under the chin, its top below the mouth
    ],
)
def test_a_bottle_held_near_the_face_is_not_drunk_from(where):
    def hand(t):
        return path(t, (0, LAP), (1.5, LAP), (2.3, TABLE), (2.6, TABLE), (3.6, where), (8, where))

    stage = Stage().play(
        8, one(hand), lambda t: [bottle(grip(hand(t)) if t >= 2.6 else grip(TABLE))]
    )
    assert stage.kinds == ["reached", "picked_up"]


def test_a_bottle_moved_across_the_face_is_not_drunk_from():
    def hand(t):
        return path(
            t, (0, LAP), (1.5, LAP), (2.3, TABLE), (2.6, TABLE), (3.4, (600, 190)),
            (4.2, (360, 190)), (5, (360, 330)), (8, (360, 330)),
        )  # fmt: skip

    stage = Stage().play(
        8, one(hand), lambda t: [bottle(grip(hand(t)) if t >= 2.6 else grip(TABLE))]
    )
    assert "drinking_started" not in stage.kinds


def test_touching_the_face_with_an_empty_hand():
    def hand(t):
        return path(t, (0, LAP), (2, LAP), (2.8, (490, 165)), (5, (490, 165)), (5.8, LAP))

    stage = Stage().play(8, one(hand), lambda t: [bottle(TABLE)])
    assert stage.kinds == ["hand_at_face"]
    assert stage.done("hand_at_face")[0].item is None


def test_a_phone_at_the_ear_is_neither_drinking_nor_a_hand_at_the_face():
    ear = (512, 152)

    def hand(t):
        return path(t, (0, LAP), (1.5, LAP), (2.3, TABLE), (2.6, TABLE), (3.6, ear), (9, ear))

    def things(t):
        return [thing("phone", hand(t) if t >= 2.6 else TABLE, (22, 40))]

    stage = Stage().play(9, one(hand), things)
    assert stage.kinds == ["reached", "picked_up", "phone_at_ear"]
    assert "near_ear" in {r[3] for r in stage.relations}


def test_someone_elses_hand_at_the_face_of_whoever_holds_nothing():
    """Person 2 holds a bottle at person 1's mouth: person 1 isn't said to drink."""

    def hand(t):
        return path(t, (0, (700, 330)), (1.5, (700, 330)), (2.3, TABLE), (2.6, TABLE),
                    (4, AT_MOUTH), (7, AT_MOUTH))  # fmt: skip

    def people(t):
        return [Person(), Person((700, 200), right=hand(t), track_id=2, segment="s2")]

    stage = Stage().play(7, people, lambda t: [bottle(grip(hand(t)) if t >= 2.6 else grip(TABLE))])
    assert "drinking_started" not in stage.kinds
    assert stage.note("picked_up").track_id == 2


def test_drinking_already_when_first_seen_needs_longer_and_is_told_as_less_certain():
    stage = Stage().play(5, one(lambda t: AT_MOUTH), lambda t: [bottle(grip(AT_MOUTH))])
    assert stage.kinds == ["holding", "drinking_started"]
    started = stage.note("drinking_started")
    assert started.quality != "strong"
    assert ("The bottle was raised to the mouth", False) in [
        (s.text, s.seen) for s in started.signs
    ]


def raised(t):
    """A cup that comes up to the mouth of whoever is in the middle, and goes down again."""
    return path(t, (0, (480, 330)), (1.5, (480, 330)), (2.3, (480, 178)), (5, (480, 178)),
                (5.8, (480, 330)), (9, (480, 330)))  # fmt: skip


ARMLESS = Person(right=None, left=None)  # in the picture, that is


def cup(centre):
    return thing("cup", centre, (40, 45))


def test_a_cup_raised_to_the_mouth_with_the_arm_out_of_the_picture():
    """No hand is seen on it, but it doesn't float: told, as weak, and naming no hand."""
    stage = Stage().play(9, lambda t: [ARMLESS], lambda t: [cup(raised(t))])
    assert stage.kinds == ["drinking_started", "drinking_finished"]
    started, finished = stage.note("drinking_started"), stage.note("drinking_finished")
    assert started.quality == finished.quality == "weak" and started.hand is None
    assert ("The hand that holds it is seen", False) in [(s.text, s.seen) for s in started.signs]
    assert finished.at - finished.began == pytest.approx(2.7, abs=0.5)
    assert stage.told.holder(stage.item("cup_01")) is None


@pytest.mark.parametrize(
    "person, where",
    [
        (Person(), raised),  # both hands are in the lap
        (ARMLESS, lambda t: (480, 178)),  # it stood there all along
        (ARMLESS, lambda t: (raised(t)[0], raised(t)[1] + 45)),  # too low
    ],
)
def test_a_cup_in_front_of_a_mouth_without_a_hand_is_not_always_drunk_from(person, where):
    stage = Stage().play(9, lambda t: [person], lambda t: [cup(where(t))])
    assert "drinking_started" not in stage.kinds


def test_a_cup_someone_else_raises_in_front_of_a_mouth():
    """Their hand is seen near it, though never clearly on it."""

    def people(t):
        x, y = raised(t)
        other = Person((700, 200), left=None, right=(x + 50, y), track_id=2, segment="s2")
        return [ARMLESS, other]

    stage = Stage().play(9, people, lambda t: [cup(raised(t))])
    assert "drinking_started" not in stage.kinds


def test_a_laptop_that_covers_the_mouth_is_not_in_the_hand_on_it():
    """Its box is large and changes as it is opened, and a hand comes to lie on it."""

    def hand(t):
        return path(t, (0, (700, 420)), (3, (700, 420)), (3.6, (560, 280)), (8, (560, 280)))

    def laptop(t):
        return thing(
            "laptop", path(t, (0, (480, 290)), (1, (480, 290)), (1.6, (480, 240))), (260, 200)
        )

    stage = Stage().play(8, one(hand), lambda t: [laptop(t)])
    assert "holding" not in stage.kinds and "using_laptop" in stage.kinds


def test_a_hand_at_the_face_is_not_said_to_be_empty_with_a_cup_beside_it():
    """The cup was last seen by the hand, and then not again: nobody knows that it isn't there."""

    def hand(t):
        return path(t, (0, LAP), (1, LAP), (1.8, (490, 165)), (4, (490, 165)))

    def things(t):
        x, y = hand(t)
        return [cup((x + 50, y))] if 0.3 <= t <= 1.7 else []

    stage = Stage().play(4, one(hand), things)
    assert "hand_at_face" not in stage.kinds


def test_a_cup_called_a_phone_at_the_mouth_is_still_the_cup():
    def things(t):
        hand, centre = drink(t)
        name = "phone" if 4.2 <= t <= 6.6 else "cup"
        return [thing(name, centre, (40, 45), 0.5)]

    stage = Stage().play(11, one(lambda t: drink(t)[0]), things)
    assert "drinking_started" in stage.kinds
    assert {n.item for n in stage.notes} == {"cup_01"}


def test_a_bottle_the_hand_hides_on_its_way_to_the_mouth():
    """Not detected from soon after it is taken: drinking is told as weak, saying why."""
    stage = Stage().play(
        11, one(lambda t: drink(t)[0]),
        lambda t: [] if 3.9 < t < 7.4 else [bottle(drink(t)[1])],
    )  # fmt: skip
    assert stage.kinds == [
        "reached", "picked_up", "drinking_started", "drinking_finished", "placed_down",
    ]  # fmt: skip
    started = stage.note("drinking_started")
    assert started.quality == "weak"
    assert ("The bottle itself is seen there", False) in [(s.text, s.seen) for s in started.signs]


def test_leaning_back_with_something_is_not_carrying_it():
    """The shoulders come a long way, and the hips stay."""

    def person(t):
        lean = path(t, (0, (0, 0)), (3, (0, 0)), (4, (-130, -20)))[0]
        made = Person((480 + lean, 200), left=hold_without_drinking(t)[0])
        pose = made.pose(t)
        pose.points[[23, 24], 0] -= lean
        made.pose = lambda _: pose
        return made

    stage = Stage().play(8, person, lambda t: [bottle(hold_without_drinking(t)[1])])
    assert "carrying" not in stage.kinds and "picked_up" in stage.kinds


def test_carrying():
    def at(t):
        return path(t, (0, (480, 200)), (4, (480, 200)), (7, (250, 200)))

    def hand(t):
        if t < 3.6:
            return path(t, (0, LAP), (1.5, LAP), (2.3, TABLE), (2.6, TABLE), (3.6, (560, 280)))
        return tuple(np.array(at(t)) + (80, 80))

    stage = Stage().play(
        9, lambda t: Person(at(t), left=hand(t), walking=4 < t < 7),
        lambda t: [bottle(grip(hand(t)) if t >= 2.6 else grip(TABLE))],
    )  # fmt: skip
    assert stage.kinds == ["reached", "picked_up", "carrying"]
    carrying = stage.done("carrying")[0]
    assert (carrying.since, carrying.until) == pytest.approx((4, 7), abs=0.5)
    assert [d.kind for d in stage.told.doings(1)] == ["holding"]


def test_two_people_beside_one_bottle_nobody_touches():
    def people(t):
        return [
            Person(left=(590, 335)),
            Person((760, 200), right=(650, 335), track_id=2, segment="s2"),
        ]

    stage = Stage().play(6, people, lambda t: [bottle(TABLE)])
    assert stage.kinds == [] and stage.ended == []


def test_the_one_whose_hand_it_moves_with_has_it_not_the_closest():
    """Person 2's hand rests right beside it all along; person 1 comes and takes it."""

    def hand(t):
        return path(t, (0, LAP), (1.5, LAP), (2.3, (606, 330)), (2.6, (606, 330)), (4, (540, 240)))

    def people(t):
        return [
            Person(left=hand(t)),
            Person((760, 200), right=(632, 335), track_id=2, segment="s2"),
        ]

    def things(t):
        moved = np.array(hand(t)) - (606, 330) if t >= 2.6 else np.zeros(2)
        return [bottle(np.array(TABLE) + moved)]

    stage = Stage().play(6, people, things)
    assert stage.note("picked_up").track_id == 1


def test_when_it_moves_with_both_their_hands_nobody_has_it():
    def hands(t):
        return path(t, (0, (560, 420)), (1.5, (560, 420)), (2.3, TABLE), (2.6, TABLE),
                    (4, (620, 240)), (6, (620, 240)))  # fmt: skip

    def people(t):
        x, y = hands(t)
        return [
            Person(left=(x - 8, y)),
            Person((760, 200), right=(x + 8, y), track_id=2, segment="s2"),
        ]

    stage = Stage().play(6, people, lambda t: [bottle(grip(hands(t)) if t >= 2.6 else grip(TABLE))])
    assert "picked_up" not in stage.kinds and "holding" not in stage.kinds
    assert (2, "uncertain") in {(r[1], r[3]) for r in stage.relations}


def test_handing_it_over():
    def first(t):
        return path(t, (0, LAP), (1.5, LAP), (2.3, TABLE), (2.6, TABLE), (4, (640, 250)),
                    (5, (640, 250)), (6, LAP))  # fmt: skip

    def second(t):
        return path(t, (0, (715, 320)), (4, (715, 320)), (4.8, (644, 254)), (5, (644, 254)),
                    (6.2, (780, 250)))  # fmt: skip

    def things(t):
        hand = TABLE if t < 2.6 else first(t) if t < 5 else second(t)
        return [bottle(grip(hand))]

    def people(t):
        return [
            Person(left=first(t)),
            Person((800, 200), right=second(t), track_id=2, segment="s2"),
        ]

    stage = Stage().play(9, people, things)
    assert stage.note("picked_up").track_id == 1
    assert stage.note("released").track_id == 1
    assert stage.told.holder(stage.item("bottle_01"))[0].track_id == 2
    assert "placed_down" not in stage.kinds


def test_one_thing_in_each_hand():
    def left(t):
        return path(t, (0, LAP), (1, LAP), (1.8, TABLE), (2.1, TABLE), (3, (570, 240)))

    def right(t):
        return path(t, (0, (435, 320)), (4, (435, 320)), (4.8, (340, 330)), (5.1, (340, 330)),
                    (6, (390, 240)))  # fmt: skip

    def things(t):
        return [
            bottle(grip(left(t)) if t >= 2.1 else grip(TABLE)),
            thing("book", right(t) if t >= 5.1 else (340, 330), (50, 40)),
        ]

    stage = Stage().play(8, lambda t: Person(left=left(t), right=right(t)), things)
    held = {(r[2], r[3]) for r in stage.relations if r[0] > 7}
    assert held == {("bottle_01", "holding"), ("book_01", "holding")}


def test_hidden_in_the_hand_for_a_while():
    """A hand round a bottle hides it, or the detector misses it: it is still held, and it is
    known not to have been seen."""

    def things(t):
        return [] if 4.6 < t < 6.2 else [bottle(hold_without_drinking(t)[1])]

    stage = Stage()
    stage.play(6, one(lambda t: hold_without_drinking(t)[0]), things)
    item = stage.item("bottle_01")
    assert not item.observed and item.guided and item.last_seen < 4.7
    assert stage.told.holder(item) is not None
    stage.play(2, one(lambda t: hold_without_drinking(t)[0]), things)
    assert stage.kinds == ["reached", "picked_up"] and stage.item("bottle_01") is item


def test_a_hand_staying_where_something_was_last_seen():
    """Out of sight for longer than any movement is remembered, with a hand still at the spot."""
    stage = Stage().play(5, one(lambda t: TABLE), lambda t: [bottle(TABLE)] if t < 0.4 else [])
    assert stage.kinds == [] and stage.item("bottle_01").state == "temporarily_lost"


def test_taken_away_unseen_is_known_from_its_place():
    """A small bottle is often not detected in a hand at all: its empty place gives it away."""
    full, empty = IMAGE.copy(), IMAGE
    x, y = TABLE
    full[y - 35 : y + 25, x - 12 : x + 12] = (30, 40, 20)

    def hand(t):
        return path(t, (0, LAP), (2, LAP), (2.8, TABLE), (3.2, TABLE), (4.4, (560, 230)),
                    (7, (560, 230)))  # fmt: skip

    def played(taken):
        return Stage().play(
            7, one(hand), lambda t: [] if t >= 2.6 else [bottle(grip(TABLE))],
            image=lambda t: empty if taken and t >= 3.2 else full,
        )  # fmt: skip

    stage = played(True)
    assert stage.kinds[:2] == ["reached", "picked_up"]
    assert stage.note("picked_up").quality == "weak"
    # Still there in the picture, and only missed by the detector: nobody took it
    assert "picked_up" not in played(False).kinds


def test_taken_away_unseen_where_two_people_reached():
    """Both their hands were at it, and nobody saw whose it left with."""
    full, empty = IMAGE.copy(), IMAGE
    x, y = TABLE
    full[y - 35 : y + 25, x - 12 : x + 12] = (30, 40, 20)
    far = (755, 320)

    def people(t):
        near = ((2, LAP), (2.8, TABLE), (3.2, TABLE), (4, LAP), (7, LAP))
        across = ((2, far), (2.8, TABLE), (3.2, TABLE), (4, far), (7, far))
        return [
            Person(left=path(t, *near)),
            Person((800, 200), right=path(t, *across), track_id=2, segment="s2"),
        ]

    stage = Stage().play(
        7, people, lambda t: [] if t >= 2.6 else [bottle(grip(TABLE))],
        image=lambda t: empty if t >= 3 else full,
    )  # fmt: skip
    assert "picked_up" not in stage.kinds and "holding" not in stage.kinds
    assert {r[1] for r in stage.relations if r[3] == "uncertain"} == {1, 2}


def test_from_one_hand_to_the_other():
    """It stays held by the same person, and is told once."""
    middle, right_lap = (480, 280), (435, 320)

    def left(t):
        return path(t, (0, LAP), (2, LAP), (2.8, TABLE), (3.2, TABLE), (4.2, middle), (5, middle),
                    (5.8, (600, 300)), (9, (600, 300)))  # fmt: skip

    def right(t):
        return path(t, (0, right_lap), (3.6, right_lap), (4.4, middle), (5, middle),
                    (6, (380, 260)), (9, (380, 260)))  # fmt: skip

    def things(t):
        return [bottle(grip(TABLE) if t < 3.2 else grip(left(t)) if t < 5 else grip(right(t)))]

    stage = Stage().play(9, lambda t: Person(left=left(t), right=right(t)), things)
    assert [k for k in stage.kinds if k != "reached"] == ["picked_up"]
    assert stage.told.holder(stage.item("bottle_01"))[1].side == "right"
    assert [d.hand for d in stage.told.doings(1) if d.kind == "holding"] == ["right"]


def test_hands_that_go_out_of_view_with_something():
    """Nobody can say where it is any more, so nobody is said to put it down or let it go."""

    def person(t):
        return Person(left=drink(t)[0] if t < 4 else None, right="lap" if t < 4 else None)

    stage = Stage().play(8, person, lambda t: [bottle(drink(t)[1])] if t < 4 else [])
    assert [k for k in stage.kinds if k != "object_gone"] == ["reached", "picked_up"]
    assert stage.told.doings(1) == []
    assert stage.done("holding")[0].until == pytest.approx(4, abs=0.3)


def test_drinking_seen_from_the_hand_alone_lasts_as_long_as_the_hand_stayed():
    """The bottle is hidden from before it is at the mouth, and then the hands are lost too."""

    def person(t):
        return Person(left=drink(t)[0] if t < 6.4 else None, right="lap" if t < 6.4 else None)

    stage = Stage().play(9.5, person, lambda t: [bottle(drink(t)[1])] if t < 3.8 else [])
    finished = stage.note("drinking_finished")
    assert finished.seconds == pytest.approx(2.2, abs=0.4)
    assert ("The bottle was lowered again", None) in [(s.text, s.seen) for s in finished.signs]
    (holding,) = stage.done("holding")
    assert holding.until < finished.at  # that rests on having seen the bottle


def test_someone_hidden_in_the_middle_of_drinking():
    """It is over when it was last seen, not when they turn up again."""

    def people(t):
        person = Person(left=drink(min(t, 5.5))[0])
        return [person] if t < 5.5 else []

    stage = Stage().play(9, people, lambda t: [bottle(drink(t)[1])] if t < 5.5 else [])
    assert stage.done("drinking")[0].until == pytest.approx(5.5, abs=0.2)
    assert "placed_down" not in stage.kinds


def test_a_thing_that_is_no_longer_visible_was_not_picked_up():
    stage = Stage().play(12, one(lambda t: LAP), lambda t: [bottle(TABLE)] if t < 3 else [])
    assert stage.kinds == ["object_gone"]
    gone = stage.note("object_gone")
    assert gone.track_id is None and gone.at == pytest.approx(3, abs=0.2)


def test_frames_the_detector_skipped_are_evidence_of_nothing():
    """The same play with the detector looking at every third frame, and then not at all."""

    def things(t):
        return [bottle(drink(t)[1])] if round(t * 12) % 3 == 0 else None

    stage = Stage().play(11, one(lambda t: drink(t)[0]), things)
    assert "picked_up" in stage.kinds and "placed_down" in stage.kinds

    stage = Stage().play(2, one(lambda t: drink(t)[0]), lambda t: [bottle(TABLE)])
    seen = stage.item("bottle_01").last_seen
    stage.play(5, one(lambda t: drink(t)[0]), lambda t: None)
    assert "picked_up" not in stage.kinds and "object_gone" not in stage.kinds
    assert stage.item("bottle_01").last_seen == seen and not stage.item("bottle_01").observed


def test_a_moving_camera_picks_nothing_up():
    """Everything in view shifts together, with a hand right beside the bottle."""

    def shift(t):
        return path(t, (0, (0, 0)), (2, (0, 0)), (4, (-160, 30)), (7, (-160, 30)))

    def moved(point, t):
        return tuple(np.array(point) + shift(t))

    stage = Stage().play(
        7, lambda t: Person(moved((480, 200), t), left=moved((604, 335), t)),
        lambda t: [bottle(moved(TABLE, t))], camera=shift,
    )  # fmt: skip
    assert stage.kinds == []
    assert stage.item("bottle_01").state == "stationary"


def test_a_shaking_camera_nobody_measured_picks_nothing_up():
    def shake(t):
        return np.array([6 * np.sin(9 * t), 4 * np.cos(7 * t)])

    stage = Stage().play(
        7, lambda t: Person(np.array([480, 200]) + shake(t), left=np.array([604, 335]) + shake(t)),
        lambda t: [bottle(np.array(TABLE) + shake(t))],
    )  # fmt: skip
    assert stage.kinds == []


def test_points_that_are_not_seen_are_not_at_zero():
    """A hidden wrist reaches for nothing, and a hidden mouth leaves drinking unsaid."""
    stage = Stage().play(5, lambda t: Person(left=None, right=None), lambda t: [bottle((30, 40))])
    assert stage.kinds == [] and stage.relations == []

    stage = Stage().play(
        11, lambda t: Person(left=drink(t)[0], hidden=(9, 10)),
        lambda t: [bottle(drink(t)[1])],
    )  # fmt: skip
    assert stage.kinds == ["reached", "picked_up", "placed_down"]


def test_a_wrist_lost_for_a_moment_lets_go_of_nothing():
    def person(t):
        return Person(left=None if 4.8 < t < 5.6 else hold_without_drinking(t)[0])

    stage = Stage().play(8, person, lambda t: [bottle(hold_without_drinking(t)[1])])
    assert stage.kinds == ["reached", "picked_up"]
    assert [d.kind for d in stage.told.doings(1)] == ["holding"]


def test_what_goes_on_ends_when_the_camera_stops():
    stage = Stage().play(6, one(lambda t: drink(t)[0]), lambda t: [bottle(drink(t)[1])])
    assert [d.kind for d in stage.told.doings(1)] == ["drinking", "holding"]
    stage.stop()
    assert {d.kind for d in stage.ended} == {"drinking", "holding"}
    assert all(d.until <= 6 for d in stage.ended)
    assert stage.told.doings(1) == []
    # Whatever is seen after it is seen afresh: nothing joins the two
    stage.play(3, one(lambda t: LAP), lambda t: [bottle(grip(TABLE))])
    assert "placed_down" not in stage.kinds and "drinking_finished" not in stage.kinds


def test_someone_who_may_be_someone_else_does_not_inherit_what_was_done():
    def person(t):
        new = {"segment": "s2", "since": 5.0} if t >= 5 else {}
        return Person(left=hold_without_drinking(t)[0], **new)

    stage = Stage()
    stage.play(5, person, lambda t: [bottle(hold_without_drinking(t)[1])])
    first = stage.told.doings(1)[0]
    stage.play(2, person, lambda t: [bottle(hold_without_drinking(t)[1])])
    second = stage.told.doings(1)[0]
    assert (first.segment_id, second.segment_id) == ("s1", "s2") and first.id != second.id
    assert [d.segment_id for d in stage.done("holding")] == ["s1"]
    assert stage.done("holding")[0].until <= 5 <= second.since + 0.1
    assert stage.kinds == ["reached", "picked_up"]  # nothing is told twice


def test_what_is_not_seen_to_go_on_as_someone_else_is_not_kept_as_theirs():
    """The bottle and the hands are lost just as it stops being certain who this is."""

    def person(t):
        after = {"segment": "s2", "since": 5.5, "left": None, "right": None} if t >= 5.5 else {}
        return Person(**({"left": drink(t)[0]} | after))

    stage = Stage().play(9, person, lambda t: [bottle(drink(t)[1])] if t < 5.5 else [])
    assert [(d.kind, d.segment_id) for d in stage.ended] == [("holding", "s1"), ("drinking", "s1")]
    assert stage.told.going_on() == []


def test_someone_who_leaves_with_it_takes_it_along():
    def people(t):
        return [Person(left=hold_without_drinking(t)[0])] if t < 6 else []

    stage = Stage()
    stage.play(6, people, lambda t: [bottle(hold_without_drinking(t)[1])])
    stage.told.leave(1, 6.0)
    stage.ended += stage.told.take_ended()
    assert [d.kind for d in stage.ended] == ["holding"]
    stage.play(20, people, lambda t: [])
    assert stage.kinds == ["reached", "picked_up", "object_gone"]


def test_memory_is_bounded():
    stage = Stage().play(40, one(lambda t: drink(t % 11)[0]), lambda t: [bottle(drink(t % 11)[1])])
    body = stage.told._bodies[1]
    assert body.points[-1][0] - body.points[0][0] <= 15.1
    assert all(len(arm.gaps) <= 1 for arm in body.arms.values())
    assert (stage.kinds.count("picked_up"), stage.kinds.count("placed_down")) == (4, 3)


# Fingers


class Fingers:
    """A hand model that finds a curled hand at every wrist it is shown."""

    def __init__(self, curled=True):
        self.asked, self.curled = [], curled

    def read(self, image, wrist, scale, time, others=()):
        self.asked.append((time, tuple(wrist), len(others)))
        points = np.tile(np.array(wrist, float), (21, 1))
        points[[5, 9, 13, 17]] += [[-6, -20], [-2, -20], [2, -20], [6, -20]]
        points[[8, 12, 16, 20]] += np.array([[-6, -28], [-2, -28], [2, -28], [6, -28]]) * (
            1 if self.curled else 1.6
        )
        points[4] += (-8, -15)
        return Hand(points, time)


def test_fingers_are_read_only_when_they_matter():
    fingers = Fingers()
    stage = Stage(fingers).play(2, one(lambda t: LAP), lambda t: [bottle((850, 100))])
    assert fingers.asked == []  # nothing is near
    stage.play(9, one(lambda t: drink(t)[0]), lambda t: [bottle(drink(t)[1])])
    # Often while it is uncertain whether something was taken, then only now and then
    assert 0 < len(fingers.asked) <= 14
    assert {n for _, _, n in fingers.asked} == {1}  # told where the other wrist is


@pytest.mark.parametrize("curled", [True, False])
def test_a_mug_held_still_since_before_the_start_is_known_by_the_fingers_round_it(curled):
    hand = (520, 270)
    stage = Stage(Fingers(curled)).play(
        5, one(lambda t: hand), lambda t: [thing("cup", (520, 252), (40, 45))]
    )
    assert stage.kinds == (["holding"] if curled else [])


def test_a_fist_taken_for_a_remote_control_is_not_held():
    """However surely it is called one, and whether the hand is still or moves about."""
    for hand in (lambda t: (520, 270), lambda t: path(t % 4, (0, (520, 270)), (2, (620, 200)))):
        found = lambda t, at=hand: [thing("remote", at(t), (40, 40), 0.8)]  # noqa: E731
        stage = Stage(Fingers()).play(5, one(hand), found)
        assert not {"holding", "picked_up", "carrying"} & set(stage.kinds)


def test_a_remote_control_taken_from_the_table_is_held():
    stage = Stage().play(
        6, one(lambda t: drink(t)[0]), lambda t: [thing("remote", drink(t)[1], (40, 20))]
    )
    assert "picked_up" in stage.kinds and "drinking_started" not in stage.kinds


# Phones, books, laptops and gestures


def test_using_a_phone_and_looking_at_a_book_need_the_head_towards_them():
    hand = (520, 290)

    def played(name, look):
        return Stage(Fingers()).play(
            6, lambda t: Person(left=hand, look=look), lambda t: [thing(name, hand, (40, 50))]
        )

    down = (3, 22)
    assert "using_phone" in played("phone", down).kinds
    assert "reading" in played("book", down).kinds
    assert "reading" not in played("book", (-24, -8)).kinds


def test_a_phone_in_use_is_not_reached_for_or_picked_up_again():
    """The other hand comes to it, and it is moved about: it was in a hand all along."""

    def phone(t):
        return path(t, (0, (510, 300)), (5, (510, 300)), (5.6, (580, 240)), (8, (580, 240)))

    def person(t):
        right = path(t, (0, (435, 320)), (3.5, (435, 320)), (4, (480, 320)))
        return Person(left=phone(t), right=right, look=(3, 22))

    stage = Stage().play(8, person, lambda t: [thing("phone", phone(t), (30, 45))])
    assert "using_phone" in stage.kinds
    assert not {"reached", "picked_up"} & set(stage.kinds)


def test_hands_on_a_laptop():
    stage = Stage().play(
        6, lambda t: Person(left=(520, 330), right=(440, 330)),
        lambda t: [thing("laptop", (480, 330), (180, 90))],
    )  # fmt: skip
    assert stage.kinds == ["using_laptop"]


def test_waving_and_a_hand_raised_still():
    def wave(t):
        return (600 + 35 * np.sin(2 * np.pi * 1.5 * t), 130)

    assert "waving" in Stage().play(5, one(wave), lambda t: []).kinds
    assert Stage().play(5, one(lambda t: (600, 130)), lambda t: []).kinds == []


def test_an_empty_hand_brought_to_the_mouth_again_and_again():
    def hand(t):
        return path(t % 3, (0, LAP), (0.8, (482, 168)), (1.4, (482, 168)), (2.2, LAP), (3, LAP))

    stage = Stage().play(12, one(hand), lambda t: [])
    assert "hand_to_mouth" in stage.kinds and "drinking_started" not in stage.kinds


def test_a_hand_that_hovers_by_the_mouth_is_not_brought_to_it_again_and_again():
    """As when holding something at the ear that isn't detected: it never goes down."""

    def hand(t):
        return path(t % 2, (0, (482, 168)), (0.5, (482, 168)), (0.7, (525, 170)),
                    (1.7, (525, 170)), (2, (482, 168)))  # fmt: skip

    stage = Stage().play(12, one(hand), lambda t: [])
    assert "hand_to_mouth" not in stage.kinds


def test_a_head_outside_the_picture_is_not_known_to_be_anywhere():
    """The model guesses where it would be, and a phone is held up to there."""
    stage = Stage().play(
        6,
        lambda t: Person((480, 45), right=(505, 20)),
        lambda t: [thing("phone", (505, 14), (22, 28))],
    )
    assert not {"phone_at_ear", "hand_at_face", "hand_moving_at_head"} & set(stage.kinds)


def test_a_head_drawn_on_the_shoulders_is_not_a_head():
    """What the model gives for someone whose head is out of view: a face, on the chest."""

    class Headless(Person):
        def pose(self, t):
            made = super().pose(t)
            made.points[:11, 1] += 45  # the nose is then 7 pixels from between the shoulders
            return made

    hand = (510, 195)
    stage = Stage().play(
        6, lambda t: Headless(right=hand), lambda t: [thing("phone", hand, (22, 28))]
    )
    assert not {"phone_at_ear", "hand_at_face", "using_phone"} & set(stage.kinds)


def test_a_hand_going_to_and_fro_at_the_head():
    def hand(t):
        return (505, 120 + 25 * np.sin(2 * np.pi * 1.2 * t))

    assert "hand_moving_at_head" in Stage().play(6, one(hand), lambda t: []).kinds


def test_distances_are_in_body_scales():
    """The gap from a wrist to the nearest edge of the box, over the size of that body."""
    stage = Stage().play(
        1, one(lambda t: (520, 330)), lambda t: [bottle((620, 330), size=(20, 60))]
    )
    relation = next(r for r in stage.told.relationships() if r["hand"] == "left")
    assert relation["distance"] == pytest.approx((610 - 520) / SCALE, abs=0.02)
    assert relation["relation"] == "near"
    assert relation["hand_at"] == pytest.approx([520, 330], abs=1)
