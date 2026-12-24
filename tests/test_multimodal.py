"""What people do when more than one way of looking at them is on: things, movement and pictures.
Bodies, boxes and the models' answers are made up: nothing here says how well it works on real
video."""

import numpy as np
import pytest
from acting import HEIGHT, IMAGE, SCALE, WIDTH, Moves, Person, Pictures, Stage, path, thing
from test_interactions import LAP, bottle, cup, drink, one, raised

from cvpipeline import interactions
from cvpipeline.activity import UNSURE
from cvpipeline.closer import Look
from cvpipeline.fusion import Paths
from cvpipeline.interactions import THINGS_ONLY
from cvpipeline.video_actions import EVERY, FRAMES, LEAD, LONGEST, SIZE

ALL = Paths()
LIPS = (495, 188)  # the left hand with a cup at the mouth, which is at (480, 160)
NOTHING = {"drinking": 0.02}
STILL, TO_MOUTH = Moves(), Moves(hand_to_mouth=0.6)


def sip(t):
    """The left hand comes up to the mouth at 4.8 s and leaves it at 6.8 s."""
    return path(t, (0, LAP), (4, LAP), (4.8, LIPS), (6.8, LIPS), (7.6, LAP))


def during(since, until, **scores):
    """What the pictures say of what was between two moments, and nothing otherwise."""
    return lambda who, t: scores if since <= t <= until else NOTHING


SIPPING = during(5.2, 7.2, drinking=0.7)


def glimpsed(t):
    """A cup, seen for a moment in the hand at the mouth."""
    x, y = sip(t)
    return [cup((x - 3, y - 5))] if 4.8 <= t <= 5.4 else []


def nothing(t):
    return []


def staged(says=NOTHING, moves=STILL, hands=None, **more):
    return Stage(hands, **{"paths": ALL, "video": Pictures(says), "moves": moves, **more})


def only(stage, kind):
    [done] = stage.done(kind)
    return done


def said(done, text):
    """Whether a sign was seen: True, False, or None for one that couldn't be checked."""
    [seen] = [sign.seen for sign in done.signs if text in sign.text]
    return seen


def at_table(stage, seconds=11):
    """The main demonstration, with a bottle in full view."""
    return stage.play(seconds, one(lambda t: drink(t)[0]), lambda t: [bottle(drink(t)[1])])


# When nothing is seen in the hand


def test_drinking_from_something_that_is_never_found():
    stage = staged(SIPPING).play(10, one(sip), nothing)
    assert stage.kinds == ["drinking_started", "drinking_finished"]
    done = only(stage, "drinking")
    assert (done.item, done.category, done.hand) == (None, None, "left")
    assert done.since == pytest.approx(4.5, abs=0.4) and done.until == pytest.approx(7.2, abs=0.4)
    # The pictures alone, and nobody saw what was in the hand
    assert (done.quality, done.source) == ("weak", "video")
    assert said(done, "What is in the hand is seen") is None
    # Before this phase it was at most this
    before = Stage().play(10, one(sip), nothing)
    assert "drinking_started" not in before.kinds


def test_movement_that_agrees_makes_it_possible():
    done = only(staged(SIPPING, TO_MOUTH).play(10, one(sip), nothing), "drinking")
    assert (done.quality, done.source) == ("fair", "movement+video")


def test_a_bottle_seen_as_well_supports_it_strongly():
    says = during(4.8, 7.0, drinking=0.7)
    stage = at_table(staged(says, TO_MOUTH))
    assert stage.kinds == [
        "reached", "picked_up", "drinking_started", "drinking_finished", "placed_down",
    ]  # fmt: skip
    done = only(stage, "drinking")
    assert (done.category, done.quality) == ("bottle", "strong")
    assert done.source == "rules+movement+video"
    assert said(done, "In the pictures it looks like drinking") is True


def test_a_bottle_seen_only_for_a_moment_in_the_hand():
    """Hidden by the fingers but for a glimpse at the mouth: too little for the rules, but it is
    no longer unknown what they drink from."""

    def found(t):
        x, y = sip(t)
        return [bottle((x - 3, y - 5))] if 5.5 <= t <= 6.1 else []

    assert "drinking_started" not in Stage().play(10, one(sip), found).kinds
    done = only(staged(SIPPING, TO_MOUTH).play(10, one(sip), found), "drinking")
    assert done.category == "bottle" and done.quality == "strong"
    assert done.source == "rules+movement+video"


# When the evidence disagrees


def test_the_pictures_see_drinking_but_both_hands_are_in_the_lap():
    stage = staged({"drinking": 0.95}).play(12, one(lambda t: LAP), nothing)
    assert stage.kinds == [] and stage.ended == []


def test_a_bottle_at_the_mouth_that_never_looked_like_drinking():
    done = only(at_table(staged(NOTHING)), "drinking")
    assert (done.quality, done.source) == ("fair", "rules")  # alone it would be strong
    assert said(done, "In the pictures it looks like drinking") is False


def test_a_phone_in_the_hand_speaks_against_drinking():
    def found(t):
        x, y = sip(t)
        return [thing("phone", (x, y - 5), (30, 50))]

    alone = staged(SIPPING, STILL).play(10, one(sip), found)
    assert "drinking_started" not in alone.kinds  # one for it, one against
    both = staged(SIPPING, TO_MOUTH).play(10, one(sip), found)
    done = only(both, "drinking")
    assert done.quality == "weak" and done.item is None  # nobody drinks from a phone
    assert said(done, "speaks against it") is False


@pytest.mark.parametrize(
    "scores", [{"eating": 0.8}, {"drinking": 0.14, "eating": 0.47, "smoking": 0.33}]
)
def test_a_glass_at_the_mouth_of_somebody_who_seems_to_eat(scores):
    """One says it is drunk, the other that it is eaten: only that a hand is there is certain.
    So it is where the pictures aren't sure of it, but find a drink the least likely."""
    stage = staged(during(5.4, 7.2, **scores), TO_MOUTH).play(10, one(sip), glimpsed)
    assert stage.kinds == ["hand_at_mouth"]
    assert only(stage, "hand_at_mouth").category is None


def test_a_glass_settles_what_the_pictures_only_find_likeliest():
    says = during(5.4, 7.2, drinking=0.38, eating=0.3, smoking=0.2)
    done = only(staged(says, TO_MOUTH).play(10, one(sip), glimpsed), "drinking")
    assert (done.category, done.quality) == ("cup", "strong")
    assert only(staged(says, TO_MOUTH).play(10, one(sip), nothing), "hand_at_mouth")


def test_a_glass_counts_for_pictures_that_are_sure_of_a_drink_by_now():
    """Whatever they found likelier when the hand had only just come up."""

    def says(who, t):
        if 5.0 <= t < 5.6:
            return {"eating": 0.45, "drinking": 0.1}
        return {"drinking": 0.42, "eating": 0.2} if 5.6 <= t <= 7.2 else NOTHING

    done = only(staged(says, TO_MOUTH).play(10, one(sip), glimpsed), "drinking")
    assert (done.category, done.quality) == ("cup", "strong")


@pytest.mark.parametrize("name", ["phone", "book"])
def test_what_is_held_before_the_mouth_is_not_eaten_or_drunk(name):
    def found(t):
        x, y = sip(t)
        return [thing(name, (x, y + 25), (30, 50))]

    says = during(5.2, 7.2, drinking=0.3, eating=0.2, smoking=0.25)
    assert "hand_at_mouth" in staged(says, TO_MOUTH).play(11, one(sip), nothing).kinds
    assert staged(says, TO_MOUTH).play(11, one(sip), found).kinds == ["holding"]


def hidden_from(since):
    """The bottle of the main demonstration, which the hand hides until it is put back."""
    return lambda t: [] if since < t < 7.4 else [bottle(drink(t)[1])]


def test_the_pictures_settle_whether_a_hidden_bottle_is_drunk_from():
    def told(stage):
        stage.play(11, one(lambda t: drink(t)[0]), hidden_from(3.9))
        assert "picked_up" in stage.kinds
        return [(done.category, done.quality) for done in stage.done("drinking")]

    assert told(Stage()) == [("bottle", "weak")]
    assert told(staged(during(4.8, 7.0, drinking=0.7), TO_MOUTH)) == [("bottle", "strong")]
    assert told(staged(NOTHING)) == []


def test_a_drink_the_pictures_contradict_ends_as_uncertain():
    """Seen nearly up at the mouth, it is told before the pictures have had their say."""
    stage = staged(NOTHING).play(11, one(lambda t: drink(t)[0]), hidden_from(4.2))
    done = only(stage, "drinking")
    assert done.quality == "weak" and done.until < 5.6
    assert said(done, "In the pictures it looks like drinking") is False


def test_a_glass_that_may_only_stand_behind_the_hand():
    """A hand is up all the time, with a phone say, and a glass is seen right beside it that never
    moved with it: what the rules take for a glass at the mouth."""
    behind = [cup((LIPS[0] - 3, LIPS[1] - 5))]

    def told(stage):
        stage.play(6, one(lambda t: LIPS), lambda t: behind)
        return [doing.quality for doing in stage.told.doings(1) if doing.kind == "drinking"]

    assert told(Stage()) == told(staged(video=None)) == ["fair"]
    # The pictures don't rule it out, but don't show a drink either
    assert told(staged({"drinking": 0.2, "eating": 0.45})) == ["weak"]
    assert told(staged(NOTHING)) == []
    assert told(staged({"drinking": 0.7})) == ["strong"]


def test_what_the_pictures_agreed_to_is_not_taken_back():
    """After the sip the mug stays before the mouth."""
    says = lambda who, t: {"drinking": 0.7} if 1.5 < t < 4 else NOTHING  # noqa: E731
    stage = staged(says).play(9, one(lambda t: LIPS), lambda t: [cup((LIPS[0] - 3, LIPS[1] - 5))])
    [doing] = [doing for doing in stage.told.doings(1) if doing.kind == "drinking"]
    assert doing.quality == "strong" and doing.since == pytest.approx(1, abs=0.2)
    assert stage.kinds.count("drinking_started") == 1 and not stage.done("drinking")


def test_what_cannot_be_told_apart_is_told_as_what_is_seen():
    says = during(5.2, 7.2, drinking=0.3, eating=0.2, smoking=0.25)
    stage = staged(says, TO_MOUTH).play(11, one(sip), nothing)
    assert stage.kinds == ["hand_at_mouth"]
    done = only(stage, "hand_at_mouth")
    assert done.quality == "fair" and done.since == pytest.approx(4.5, abs=0.4)


def test_broad_at_first_and_known_better_later_is_one_thing():
    def says(who, t):
        if 5.2 <= t < 7.4:
            return {"eating": 0.4, "drinking": 0.3}
        return {"drinking": 0.8} if 7.4 <= t <= 9.4 else NOTHING

    def hand(t):
        return path(t, (0, LAP), (4, LAP), (4.8, LIPS), (9, LIPS), (9.8, LAP))

    stage = staged(says).play(13, one(hand), nothing)
    assert stage.kinds == ["hand_at_mouth", "drinking_started", "drinking_finished"]
    assert len({note.doing for note in stage.notes}) == 1
    done = only(stage, "drinking")
    assert not stage.done("hand_at_mouth") and done.since == pytest.approx(4.5, abs=0.4)


def test_an_answer_that_flickers_does_not_tell_it_twice():
    says = lambda who, t: {"drinking": 0.7 if int(t * 2) % 3 else 0.3} if t > 5.2 else NOTHING  # noqa: E731
    hand = lambda t: path(t, (0, LAP), (4, LAP), (4.8, LIPS), (12, LIPS), (12.8, LAP))  # noqa: E731
    stage = staged(says).play(17, one(hand), nothing)
    assert stage.kinds == ["drinking_started", "drinking_finished"]


def test_the_first_thing_stands_while_the_hand_stays():
    says = lambda who, t: NOTHING if t < 5.2 else {"drinking": 0.8} if t < 8 else {"eating": 0.8}  # noqa: E731
    hand = lambda t: path(t, (0, LAP), (4, LAP), (4.8, LIPS), (9.5, LIPS), (10.3, LAP))  # noqa: E731
    stage = staged(says).play(15, one(hand), nothing)
    assert stage.kinds == ["drinking_started", "drinking_finished"]


def test_a_hand_that_comes_up_again_may_do_something_else():
    def says(who, t):
        if 5.2 <= t < 7:
            return {"eating": 0.8}
        return {"drinking": 0.8} if t > 8 else NOTHING

    def hand(t):
        return path(
            t, (0, LAP), (4, LAP), (4.8, LIPS), (6.6, LIPS), (7.1, LAP), (7.6, LAP), (8.1, LIPS),
            (10.5, LIPS), (11.3, LAP),
        )  # fmt: skip

    stage = staged(says).play(16, one(hand), nothing)
    eating, drinking = only(stage, "eating"), only(stage, "drinking")
    assert eating.until <= drinking.since and eating.id != drinking.id


# Other things hands do up there


def combing(t):
    if t < 3 or t > 9:
        return LAP
    return (505 + 12 * np.sin(4 * t), 150 + 28 * np.sin(5 * t))


def test_hair_being_combed():
    says = during(3.8, 9, combing_hair=0.8)
    moves = Moves(combing_hair=0.5)
    stage = staged(says, moves).play(13, one(combing), nothing)
    assert stage.kinds == ["combing_hair"]
    done = only(stage, "combing_hair")
    assert done.quality == "fair" and done.until == pytest.approx(9, abs=0.5)
    # Nearly everybody who does moves in a way the forest knows. Somebody who doesn't, does not
    assert "combing_hair" not in staged(says, STILL).play(13, one(combing), nothing).kinds


def test_nobody_combs_their_hair_with_a_cup():
    held = lambda t: [cup(combing(t))]  # noqa: E731
    stage = staged(during(3.8, 9, combing_hair=0.8), Moves(combing_hair=0.5))
    assert "combing_hair" not in stage.play(13, one(combing), held).kinds


def test_a_hand_at_the_ear_with_nothing_seen_in_it():
    ear = (506, 150)
    hand = lambda t: path(t, (0, LAP), (3, LAP), (3.8, ear), (8, ear), (8.8, LAP))  # noqa: E731
    stage = staged(NOTHING).play(12, one(hand), nothing)
    assert stage.kinds == ["hand_at_ear"]  # and not that they touched their face as well
    done = only(stage, "hand_at_ear")
    assert done.since == pytest.approx(3.6, abs=0.4) and done.until == pytest.approx(8.2, abs=0.4)
    assert said(done, "Nothing is seen in it") is True
    # Which isn't said while something is that doesn't just stand there
    near = thing("bottle", (ear[0] + 40, ear[1] - 10), (24, 40))
    stage = staged(NOTHING).play(5.5, one(hand), lambda t: [near] * (t > 5))
    [going] = stage.told.going_on()
    assert going.kind == "hand_at_ear" and [sign.seen for sign in going.signs] == [True]


@pytest.mark.parametrize("where", [(480, 108), (500, 112), (462, 110)])
def test_a_hand_resting_on_top_of_the_head_is_not_at_an_ear(where):
    # The ears are at 146 and a body scale is 91 pixels here: the top of a head is as near an ear
    # as a hand held to it is, so it was said to be at the ear
    hand = lambda t: path(t, (0, LAP), (3, LAP), (3.8, where), (8, where), (8.8, LAP))  # noqa: E731
    stage = staged(NOTHING).play(12, one(hand), nothing)
    assert stage.kinds == ["hand_on_head"]  # and neither at the ear nor at the face
    done = only(stage, "hand_on_head")
    assert done.since == pytest.approx(3.6, abs=0.4) and done.until == pytest.approx(8.2, abs=0.4)
    assert said(done, "It is above the ears") is True


@pytest.mark.parametrize("where", [(506, 150), (512, 136), (506, 168)])
def test_a_hand_beside_the_head_is_still_at_the_ear(where):
    hand = lambda t: path(t, (0, LAP), (3, LAP), (3.8, where), (8, where), (8.8, LAP))  # noqa: E731
    assert staged(NOTHING).play(12, one(hand), nothing).kinds == ["hand_at_ear"]


def test_touching_the_face_waits_for_what_the_pictures_say():
    face = (480, 150)
    hand = lambda t: path(t, (0, LAP), (3, LAP), (3.6, face), (5.4, face), (6, LAP))  # noqa: E731
    assert staged(NOTHING).play(9, one(hand), nothing).kinds == ["hand_at_face"]
    drinks = staged(during(4, 6, drinking=0.8)).play(9, one(hand), nothing)
    assert drinks.kinds == ["drinking_started", "drinking_finished"]


# Several things at once, and several people


def test_holding_a_book_in_one_hand_and_drinking_with_the_other():
    book = (430, 300)
    person = lambda t: Person(left=sip(t), right=book, look=(-3, 22))  # noqa: E731
    stage = staged(SIPPING).play(10, person, lambda t: [thing("book", book, (60, 50))])
    assert {"reading", "drinking_started"} <= set(stage.kinds)
    reading, drinking = only(stage.stop(), "reading"), only(stage, "drinking")
    assert reading.since < drinking.since and drinking.hand == "left"
    assert drinking.category is None  # not from the book, which is in the other hand


def two(first, second):
    return lambda t: [
        Person((250, 200), left=np.add(first(t), (-230, 0)), track_id=1, segment="a"),
        Person((700, 200), left=np.add(second(t), (220, 0)), track_id=2, segment="b"),
    ]


def test_an_answer_counts_only_for_whom_it_is_about():
    """Both have a hand up. Only the pictures of the second look like drinking."""
    says = lambda who, t: {"drinking": 0.8} if who == "b" and t > 5.2 else NOTHING  # noqa: E731
    stage = staged(says, TO_MOUTH).play(10, two(sip, sip), nothing)
    assert {n.track_id for n in stage.notes if n.kind == "drinking_started"} == {2}
    # And if only the first has a hand up, the pictures of the second say nothing of either
    stage = staged(lambda who, t: {"drinking": 0.8} if who == "b" else NOTHING)
    assert "drinking_started" not in stage.play(10, two(sip, lambda t: LAP), nothing).kinds


def test_each_is_shown_with_nobody_else_in_the_picture():
    image = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    people = two(sip, sip)(0)
    for person, colour in zip(people, ((255, 0, 0), (0, 0, 255)), strict=True):
        x1, y1, x2, y2 = (int(max(0, v)) for v in person.box)
        image[y1:y2, x1:x2] = colour
    colours = {}

    class Watching(Pictures):
        def show(self, who, at, shown):
            assert shown.shape == (SIZE, SIZE, 3)
            blue = (shown[:, :, 0] > 200) & (shown[:, :, 2] < 50)
            red = (shown[:, :, 2] > 200) & (shown[:, :, 0] < 50)
            colours.setdefault(who, []).append((blue.any(), red.any()))
            super().show(who, at, shown)

    staged(video=Watching(NOTHING)).play(8, two(sip, sip), nothing, image=image)
    assert set(colours["a"]) == {(True, False)} and set(colours["b"]) == {(False, True)}


def test_people_doing_different_things():
    says = lambda who, t: SIPPING(who, t) if who == "a" else NOTHING  # noqa: E731
    stage = staged(says, TO_MOUTH).play(
        10, lambda t: [Person((250, 200), np.add(sip(t), (-230, 0)), track_id=1, segment="a"),
                       Person((700, 200), (740, 290), look=(3, 22), track_id=2, segment="b")],
        lambda t: [thing("phone", (740, 290), (40, 50))],
    )  # fmt: skip
    stage.stop()
    assert {d.kind for d in stage.ended if d.track_id == 1} == {"drinking"}
    assert "using_phone" in {d.kind for d in stage.ended if d.track_id == 2}
    assert "drinking" not in {d.kind for d in stage.ended if d.track_id == 2}


def test_whoever_may_be_somebody_else_begins_without_a_past():
    """In the middle of drinking it becomes uncertain who they are."""
    person = lambda t: Person(left=sip(t), segment="a" if t < 6 else "b", since=0 if t < 6 else 6)  # noqa: E731
    stage = staged(lambda who, t: SIPPING(who, t) if who == "a" else NOTHING)
    stage.play(10, person, nothing)
    assert "a" in stage.told._video.forgot
    done = only(stage, "drinking")
    assert done.segment_id == "a" and done.until <= 6.1


# What is late, or fails


class Late(Pictures):
    """Answers about `behind` seconds ago."""

    def __init__(self, says, behind):
        super().__init__(says)
        self.behind = behind

    def answer(self, who):
        kept, times = self.shown, self.shown.get(who, [])
        self.shown = {who: [t for t in times if t <= times[-1] - self.behind]} if times else {}
        try:
            return super().answer(who)
        finally:
            self.shown = kept


def test_a_slow_model_still_tells_when_it_was():
    stage = staged(video=Late(SIPPING, 1.0)).play(11, one(sip), nothing)
    done = only(stage, "drinking")
    assert done.since == pytest.approx(4.5, abs=0.4) and done.until == pytest.approx(7.0, abs=0.5)


def test_one_that_is_too_slow_tells_nothing():
    stage = staged(video=Late(SIPPING, 2.0)).play(12, one(sip), nothing)
    assert "drinking_started" not in stage.kinds and stage.told._bodies[1].case.answers


def test_without_the_video_model_the_rest_goes_on():
    broken = Pictures(SIPPING)
    broken.problem = "no such file"
    assert only(at_table(staged(video=broken)), "drinking").quality == "strong"
    assert not broken.shown
    assert only(at_table(staged(video=None)), "drinking").quality == "strong"


def test_a_model_that_breaks_in_the_middle_ends_what_only_it_told():
    video = Pictures({"drinking": 0.8})
    stay = lambda t: path(t, (0, LAP), (2, LAP), (2.8, LIPS))  # noqa: E731
    stage = staged(video=video).play(6, one(stay), nothing)
    assert [d.kind for d in stage.told.doings(1)] == ["drinking"]
    video.problem = "out of memory"
    stage.play(5, one(stay), nothing)
    assert "drinking" not in [d.kind for d in stage.told.doings(1)]
    assert only(stage, "drinking").until < 8


# How little is looked at


def test_nobody_is_watched_while_both_hands_are_seen_to_rest():
    stage = staged()
    stage.play(25, one(lambda t: LAP), nothing)
    assert not stage.told._video.shown and not stage.told._video.forgot


def test_whose_hands_are_out_of_view_is_watched_now_and_then():
    video = Pictures(NOTHING)
    seen = []
    show = video.show
    video.show = lambda who, at, image: (seen.append(at), show(who, at, image))
    staged(video=video).play(24, lambda t: Person(left=None, right=None), nothing)
    turns = np.split(np.array(seen), np.flatnonzero(np.diff(seen) > 1) + 1)
    assert len(turns) == 3  # every ten seconds, for about four
    assert all(3 < turn[-1] - turn[0] < 5.5 for turn in turns[:2])


def test_pictures_are_taken_at_an_even_pace_whatever_the_frame_rate():
    for fps in (6, 15, 30):
        stage = staged({"eating": 0.3})
        stage.play(8, one(lambda t: LIPS), nothing, fps=fps)
        times = np.array(stage.told._video.shown["s1"])
        assert np.diff(times).mean() == pytest.approx(EVERY, abs=0.02)


def test_a_hand_that_comes_up_begins_with_the_moment_before():
    video = Pictures(NOTHING)
    staged(video=video).play(5.2, one(sip), nothing)
    first = video.shown["s1"][:LEAD]
    assert len(first) == LEAD and np.ptp(first) == pytest.approx((LEAD - 1) * EVERY, abs=0.1)


def test_no_more_than_two_are_watched_at_once():
    video = Pictures({"eating": 0.3})

    def four(t):
        return [
            Person((130 + 230 * i, 200), left=(145 + 230 * i, 188), track_id=i, segment=str(i))
            for i in range(4)
        ]

    stage = staged(video=video).play(6, four, nothing)
    assert interactions.WATCHED == 2
    assert sum(b.watched is not None for b in stage.told._bodies.values()) == 2


def test_watching_begins_again_when_a_sip_would_be_lost_in_a_long_nothing():
    """The hand has been up at the chin for long; then the cup comes to the mouth."""
    near = (500, 262)  # 1.1 body scales from the mouth
    hand = lambda t: path(t, (0, near), (5, near), (5.5, LIPS), (7, LIPS))  # noqa: E731
    video = Pictures(NOTHING)
    staged(video=video).play(5, one(hand), nothing)  # within one look: no longer than LONGEST
    assert len(video.shown["s1"]) > FRAMES and not [w for w in video.forgot[1:] if w == "s1"]
    stage = staged(video=(video := Pictures(NOTHING)))
    stage.play(6.2, one(hand), nothing)
    assert len(video.shown["s1"]) < FRAMES  # and what they show now is only of that
    assert video.shown["s1"][0] > 4.4


# A closer look at the hand


class Closer:
    """Sees `there(hand)`: detections, given where the hand is."""

    problem = None

    def __init__(self, there):
        self.there, self.looks, self.candidates = there, [], []
        self.problem = None

    def by_hand(self, image, hands, turn=0, known=()):
        self.looks.append(tuple(hands[0].point))
        return Look((0, 0, 100, 100), "hand", (hands[0].side,), found=self.there(hands[0].point))

    def at(self, image, box, hands=(), known=()):
        self.candidates.append(box)
        return None

    @staticmethod
    def shows_more(shape, box):
        return False


def test_a_bottle_only_the_closer_look_finds():
    closer = Closer(lambda hand: [bottle((hand[0], hand[1] - 5), confidence=0.6)])
    paths = Paths(movement=False, video=False)
    stage = Stage(paths=paths, closer=closer).play(11, one(lambda t: drink(t)[0]), nothing)
    done = only(stage, "drinking")
    assert done.category == "bottle" and done.source == "rules"
    assert "drinking_started" not in Stage().play(11, one(lambda t: drink(t)[0]), nothing).kinds


def test_looking_closer_is_for_a_hand_that_does_something():
    closer = Closer(lambda hand: [])
    paths = Paths(movement=False, video=False)
    Stage(paths=paths, closer=closer).play(10, one(lambda t: LAP), nothing)
    assert closer.looks == []
    # While nothing is found, ever more seldom
    stage = Stage(paths=paths, closer=closer).play(20, one(lambda t: LIPS), nothing)
    assert 4 <= len(closer.looks) <= 9
    # and not at what is being seen anyway
    closer.looks.clear()
    at_table(Stage(paths=paths, closer=closer))
    assert len(closer.looks) <= 3
    assert stage.told.looks <= 1


def test_what_is_followed_already_is_not_looked_at_again_and_again():
    """A phone held a little beside where the hand is thought to be, so not known to be in it."""
    closer = Closer(lambda hand: [thing("phone", (hand[0] + 45, hand[1]), confidence=0.7)])
    paths = Paths(movement=False, video=False)
    stage = Stage(paths=paths, closer=closer).play(1.0, one(lambda t: LIPS), nothing)
    assert [i.category for i in stage.told.items.confirmed()] == ["phone"]
    assert 3 <= len(closer.looks) <= 5  # one after the other, until it was believed
    stage.play(19, one(lambda t: LIPS), nothing)
    assert len(closer.looks) <= 11
    assert len(stage.told.items.confirmed()) == 1  # still that one


def test_nothing_is_made_of_a_pose_that_is_out_of_date():
    closer = Closer(lambda t: [])
    stage = staged(SIPPING, TO_MOUTH, closer=closer)
    stage.play(10, lambda t: Person(left=sip(t), fresh=False), nothing)
    assert stage.kinds == [] and closer.looks == [] and not stage.told._video.shown
    # The same if it was good until a moment ago
    stage = staged(closer=closer).play(1, one(lambda t: LIPS), nothing)
    looks, shown = len(closer.looks), len(stage.told._video.shown["s1"])
    assert looks and shown
    stage.play(5, lambda t: Person(left=LIPS, fresh=False), nothing)
    assert len(closer.looks) == looks
    assert len(stage.told._video.shown["s1"]) <= shown + 1 + interactions.FRESH / EVERY


def test_no_closer_look_at_a_hand_whose_wrist_went_out_of_sight():
    """Fingers alone don't say where a hand is: they are the least certain of the body's points."""
    closer = Closer(lambda hand: [])
    stage = staged(closer=closer).play(1, one(lambda t: LIPS), nothing)
    looks = len(closer.looks)
    stage.play(5, lambda t: Person(left=LIPS, hidden=(interactions.WRIST["left"],)), nothing)
    assert looks and len(closer.looks) == looks


def test_somebody_too_far_away_for_a_picture_is_followed_all_the_same(monkeypatch):
    monkeypatch.setattr(interactions, "picture", lambda *where: None)
    stage = staged(SIPPING, TO_MOUTH)
    at_table(stage)
    assert not stage.told._video.shown
    assert only(stage, "drinking").source == "rules"


def test_a_pose_is_wanted_at_once_while_a_hand_is_up():
    stage = staged(NOTHING).play(5.5, one(sip), nothing)
    assert stage.told.wants_pose(1) == 0.0  # though nothing is seen in it
    assert stage.play(5, one(sip), nothing).told.wants_pose(1) == 0.2
    stage.told.paths = Paths(objects=False, closer=False, movement=False, video=False)
    assert stage.play(1, one(sip), nothing).told.wants_pose(1) is None


def test_no_closer_look_in_a_frame_the_detector_skipped():
    closer = Closer(lambda hand: [])
    stage = Stage(paths=Paths(movement=False, video=False), closer=closer)
    stage.play(5, one(lambda t: LIPS), lambda t: None)
    assert closer.looks == []


# Switching ways of recognising on and off


def test_things_alone_is_what_it_was_before():
    before = at_table(Stage())
    off = at_table(staged(SIPPING, TO_MOUTH, paths=THINGS_ONLY))
    told = [[(n.kind, n.at, n.quality, n.signs) for n in s.notes] for s in (before, off)]
    assert told[0] == told[1] and not off.told._video.shown


def test_switching_the_pictures_off_ends_what_they_told():
    stay = lambda t: path(t, (0, LAP), (2, LAP), (2.8, LIPS))  # noqa: E731
    stage = staged({"drinking": 0.8}).play(6, one(stay), nothing)
    assert [d.kind for d in stage.told.doings(1)] == ["drinking"]
    stage.told.paths = Paths(video=False)
    shown = len(stage.told._video.shown.get("s1", []))
    stage.play(2, one(stay), nothing)
    assert "drinking" not in [d.kind for d in stage.told.doings(1)]
    assert only(stage, "drinking").until <= 6
    assert shown and not stage.told._video.shown  # and nobody is watched any more
    stage.told.paths = ALL
    stage.play(4, one(stay), nothing)
    assert "drinking" in [d.kind for d in stage.told.doings(1)]


def test_without_things_nothing_is_said_of_them():
    stage = staged(SIPPING, TO_MOUTH, paths=Paths(objects=False, closer=False))
    stage.play(10, one(sip), lambda t: [bottle(np.add(sip(t), (0, -5)))])
    done = only(stage, "drinking")
    assert done.category is None and done.source == "movement+video"
    assert not {"picked_up", "holding"} & {n.kind for n in stage.notes}


def test_switching_things_off_lets_go_of_what_was_held():
    stage = at_table(staged(NOTHING), 4)
    [held] = [d for d in stage.told.doings(1) if d.kind == "holding"]
    stage.told.paths = Paths(objects=False, closer=False)
    stage.play(2, one(lambda t: drink(t)[0]), lambda t: [bottle(drink(t)[1])])
    assert stage.told.doings(1) == [] and stage.told.relationships() == []
    assert only(stage, "holding").id == held.id and only(stage, "holding").until <= 4
    assert "placed_down" not in stage.kinds  # nobody saw that


def test_a_mug_raised_with_the_arm_out_of_view_is_told_better_with_the_pictures():
    armless = Person(left=None, right=None)
    says = during(2.5, 6, drinking=0.7)
    stage = staged(says).play(9, lambda t: armless, lambda t: [cup(raised(t))])
    done = only(stage, "drinking")
    assert done.category == "cup" and done.quality == "fair"  # by the rules alone it is weak
    assert done.source == "rules+video"
    # It isn't said to have begun before it did, nor thought less of once the cup is lowered
    assert done.since == pytest.approx(2.3, abs=0.5) and done.until == pytest.approx(5, abs=0.5)
    assert said(done, "The cup came up to the mouth") is True


# Activities taught at home


class Taught:
    """A layer that says what `says(t)` does of whatever the video model answered; it is asked
    every half second."""

    background = frozenset({"none"})

    def __init__(self, says, clock):
        self.says, self.clock = says, clock

    def predict(self, rows):
        assert len(rows) == 1 and np.isfinite(rows).all()
        return [type("Found", (), {"label": self.says(self.clock())})()]


def learned(says):
    stage = staged(NOTHING)
    stage.told.taught = Taught(says, lambda: stage.now)
    return stage


def test_an_activity_taught_at_home():
    stage = learned(lambda t: "Watering plants" if 5 <= t <= 9 else "none")
    stage.play(14, one(lambda t: LAP), nothing)
    assert stage.kinds == ["custom"]
    note, done = stage.note("custom"), only(stage, "custom")
    assert note.category == done.category == "Watering plants"
    assert (done.quality, done.source, done.item) == ("fair", "video", None)
    assert done.since == pytest.approx(5, abs=0.6) and done.until == pytest.approx(9.5, abs=1.6)
    assert "of the last" in done.signs[0].text


def test_a_taught_activity_needs_most_of_the_latest_answers():
    flickers = learned(lambda t: "Knitting" if int(t * 2) % 2 else "none")
    assert flickers.play(12, one(lambda t: LAP), nothing).kinds == []
    unsure = learned(lambda t: UNSURE)
    assert unsure.play(8, one(lambda t: LAP), nothing).kinds == []


def test_one_taught_activity_after_another():
    stage = learned(lambda t: "Knitting" if t < 7 else "Watering plants")
    stage.play(14, one(lambda t: LAP), nothing).stop()
    assert [d.category for d in stage.done("custom")] == ["Knitting", "Watering plants"]


def test_a_taught_activity_goes_on_beside_what_else_is_seen():
    stage = at_table(learned(lambda t: "Knitting"))
    assert {"custom", "drinking_started", "picked_up"} <= set(stage.kinds)
    assert stage.told.doings(1)[0].kind == "custom"


def test_switching_a_taught_model_off_ends_what_it_told():
    stage = learned(lambda t: "Knitting").play(6, one(lambda t: LAP), nothing)
    assert [d.category for d in stage.told.doings(1)] == ["Knitting"]
    stage.told.taught = None
    stage.play(1, one(lambda t: LAP), nothing)
    assert stage.told.doings(1) == [] and only(stage, "custom").until <= 6


def test_what_was_taught_is_asked_what_the_video_model_answered():
    asked = []

    class Noting(Taught):
        def predict(self, rows):
            asked.append(rows[0])
            return super().predict(rows)

    stage = staged(NOTHING, video=Pictures(NOTHING, lambda who, t: np.full(600, t)))
    stage.told.taught = Noting(lambda t: "Knitting", lambda: stage.now)
    stage.play(8, one(lambda t: LAP), nothing)
    times = np.array([row[0] for row in asked])
    assert (times[0], np.ptp(asked[0])) == (pytest.approx(0.8, abs=0.1), 0)  # LEAST pictures in
    assert np.diff(times).min() >= interactions.VOTE_EVERY - 1e-6 and np.diff(times).max() < 0.8


def test_hands_at_rest_are_watched_for_as_long_as_something_taught_is_switched_on():
    stage = learned(lambda t: "none").play(12, one(lambda t: LAP), nothing)
    times, video = np.array(stage.told._video.shown["s1"]), stage.told._video
    assert np.diff(times).max() == pytest.approx(EVERY, abs=0.1)
    assert video.forgot == ["s1", "s1"]  # when it began, and one look later
    stage.told.taught = None
    shown = len(video.shown["s1"])
    stage.play(6, one(lambda t: LAP), nothing)
    assert "s1" not in video.shown or len(video.shown["s1"]) == shown  # as without one


def test_a_look_at_somebody_lasts_only_as_long_as_the_looks_it_learned_from():
    began = []

    class Looking(Pictures):
        def forget(self, who):
            began.append(stage.now)
            super().forget(who)

        def answer(self, who):
            answer = super().answer(who)
            assert answer is None or answer.at - self.shown[who][0] <= LONGEST + LEAD * EVERY
            return answer

    stage = staged(NOTHING, video=Looking(NOTHING))
    stage.told.taught = Taught(lambda t: "Knitting", lambda: stage.now)
    stage.play(20, one(lambda t: LAP), nothing)
    assert np.diff(began) == pytest.approx(LONGEST, abs=2 * EVERY) and len(began) == 4
    # It begins with the pictures it had, and what it said goes on counting meanwhile: one
    # activity all along, never over and begun again
    assert [d.category for d in stage.told.doings(1)] == ["Knitting"]
    assert stage.done("custom") == []


def test_more_people_than_can_be_watched_take_turns_at_what_was_taught():
    def three(t):
        return [Person((200 + 280 * i, 200), track_id=i, segment=str(i)) for i in range(3)]

    stage = learned(lambda t: "none")
    watched = set()
    for _ in range(12):
        stage.play(1, three, nothing)
        now = {b.segment_id for b in stage.told._bodies.values() if b.watched is not None}
        assert len(now) == interactions.WATCHED
        watched |= now
    assert watched == {"0", "1", "2"}
    [waiting] = [who for who, body in stage.told._bodies.items() if body.watched is None]
    turn = "The video model isn't watching: it is somebody else's turn"
    assert turn in stage.told.diagnosis(waiting)["missing"]


def test_what_was_taught_is_not_told_with_the_video_model_switched_off():
    stage = learned(lambda t: "Knitting").play(6, one(lambda t: LAP), nothing)
    assert [d.category for d in stage.told.doings(1)] == ["Knitting"]
    stage.told.paths = Paths(video=False)
    stage.play(4, one(lambda t: LAP), nothing)
    assert stage.told.doings(1) == [] and only(stage, "custom").until <= 6


def test_what_one_taught_model_said_does_not_count_for_the_next():
    stage = learned(lambda t: "Knitting").play(6, one(lambda t: LAP), nothing)
    stage.told.taught = Taught(lambda t: "none", lambda: stage.now)
    stage.play(3, one(lambda t: LAP), nothing)
    assert stage.told.doings(1) == []
    assert {name for _, name in stage.told._bodies[1].votes} == {"none"}


# What is shown of it


def test_what_each_way_of_looking_makes_of_someone():
    stage = staged(SIPPING, TO_MOUTH).play(6.5, one(sip), nothing)
    found = stage.told.diagnosis(1)
    assert found["rules"] is None and found["watching"]
    assert found["movement"]["kind"] == "hand_to_mouth" and found["movement"]["share"] == 0.6
    assert found["movement"]["hand"] == "left"
    video = found["video"]
    assert (video["kind"], video["share"], video["sure"]) == ("drinking", 0.7, True)
    assert video["top"] == [["a class", 0.5]] and 0 <= video["age"] <= EVERY
    assert found["missing"] == ["Nothing is seen in a hand"]
    # What the frame waited for, and what the video model took for a picture, beside it
    assert {"movement_ms", "video_ms"} <= set(stage.told.costs)
    assert stage.told.costs["video_model_ms"] == Pictures.took
    # With the hands down again nobody is watched, and it says so
    stage.play(6, one(sip), nothing)
    rested = stage.told.diagnosis(1)
    assert not rested["watching"]
    assert "The video model isn't watching: no hand is up" in rested["missing"]
    # What the rules say of what is held, by themselves
    holds = at_table(staged(NOTHING), 4).told.diagnosis(1)["rules"]
    assert (holds["kind"], holds["category"], holds["quality"]) == ("holding", "bottle", "strong")
    # and of someone it can't make anything of
    hidden = staged().play(4, lambda t: Person(left=None, hidden=(9, 10)), nothing)
    missing = hidden.told.diagnosis(1)["missing"]
    assert "The mouth can't be seen" in missing and "The left hand can't be seen" in missing
    assert hidden.told.diagnosis(9) == {}


def test_the_last_thing_they_did_that_was_not_uncertain():
    stage = staged(SIPPING, TO_MOUTH).play(6, one(sip), nothing)
    assert stage.told.last_done(1) is None  # it goes on
    stage.play(4, one(sip), nothing)
    assert stage.told.last_done(1).kind == "drinking"
    assert staged(SIPPING, STILL).play(10, one(sip), nothing).told.last_done(1) is None  # weak
    # Holding it lasted longer, but says less
    assert at_table(Stage()).told.last_done(1).kind == "drinking"


def test_memory_is_bounded():
    stage = staged({"eating": 0.6}, TO_MOUTH, taught=None)
    bites = lambda t: path(t % 3, (0, LAP), (1, LIPS), (1.6, LIPS), (3, LAP))  # noqa: E731
    stage.play(90, one(bites), nothing, fps=10)
    [body] = stage.told._bodies.values()
    assert len(body.case.visits) <= 4 and len(body.pictures) <= LEAD
    assert len(body.points) <= 10 * interactions.MEMORY + 2
    assert body.scale == pytest.approx(SCALE, rel=0.05) and IMAGE.any()
