"""What evidence that agrees, disagrees, is missing or is old comes to."""

import itertools

import pytest

from cvpipeline.fusion import (
    AGREE,
    BACKED,
    COMBING,
    DRINKING,
    EATING,
    FAIR,
    FRAMES,
    HAND_TO_MOUTH,
    HEARD,
    LATE,
    PAUSE,
    SMOKING,
    STALE,
    STRONG,
    SURE,
    UNSEEN,
    WEAK,
    Case,
    Visit,
    backed,
    support,
    unlike,
    weighed,
)  # fmt: skip
from cvpipeline.video_actions import OTHER, Answer

AWAY, THERE = 1.8, 0.4  # body scales from the mouth: a hand in the lap, and one with a cup


def answer(at, span=1.4, frames=8, **scores):
    return Answer(at - span, at, frames, {**scores, OTHER: 1 - sum(scores.values())}, ())


class Play:
    """One person's hands and what the video model says of them, ten times a second. It is judged
    each time, as a room would."""

    def __init__(self):
        self.case, self.now, self.judged = Case(), 0.0, None

    def go(self, seconds, left=AWAY, right=AWAY, says=None, thing=None, raised=False, **more):
        end = self.now + seconds
        while self.now < end - 1e-9:
            for side, gap in (("left", left), ("right", right)):
                gap = gap(self.now) if callable(gap) else gap
                self.case.follow(self.now, side, gap, 80, thing, raised)
            if says is not None and round(self.now * 10) % 2 == 0:
                self.case.saw(answer(self.now, **more, **says))
            self.judged = self.case.judge(self.now)
            self.now = round(self.now + 0.1, 6)
        return self

    def hears(self, *answers):
        """Answers that come in after the latest frame."""
        for each in answers:
            self.case.saw(each)
        self.judged = self.case.judge(round(self.now - 0.1, 6))
        return self.judged


# How evidence is counted


def test_agreement_is_counted_and_never_averaged():
    assert support(True, True, True) == STRONG
    assert support(True, None, True) == support(None, True, True) == FAIR
    assert support(True, False, True) == WEAK  # two for it, one against
    assert support(None, None, True) == WEAK  # the pictures alone
    assert support(False, None, True) is None  # and against something that was seen
    # Without the pictures nothing here says what a hand at the mouth is there for
    for things, moves in itertools.product((True, False, None), repeat=2):
        if (things, moves) != (True, True):
            assert support(things, moves, None) is None


def test_the_pictures_move_what_was_found_by_one_step():
    assert weighed(WEAK, True) == FAIR and weighed(STRONG, True) == STRONG
    assert weighed(STRONG, False) == FAIR and weighed(WEAK, False) == WEAK
    assert weighed(FAIR, None) == FAIR


def test_an_arm_that_does_not_move_that_way():
    visit = Visit("left", 0, 1, True)
    assert backed(visit, DRINKING) is None  # nobody measured it
    visit.shares = {HAND_TO_MOUTH: BACKED[HAND_TO_MOUTH], COMBING: 0.0}
    assert backed(visit, DRINKING) is backed(visit, EATING) is True
    assert backed(visit, COMBING) is False  # nearly everybody who combs reaches it
    visit.shares = {HAND_TO_MOUTH: 0.1}
    assert backed(visit, DRINKING) is None  # but many who drink don't


# When the pictures are believed


def test_a_hand_that_goes_to_the_mouth_while_they_look_like_drinking():
    play = Play().go(3, says={DRINKING: 0.05}).go(1.5, left=THERE, says={DRINKING: 0.7})
    judged = play.judged
    assert (judged.kind, judged.visit.side) == (DRINKING, "left")
    assert judged.since == pytest.approx(3.0) and judged.at == pytest.approx(4.4)
    assert judged.visit.came and judged.visit.bent


def test_one_answer_is_not_enough():
    play = Play().go(3).go(0.6, left=THERE)
    assert play.hears(answer(3.5, **{DRINKING: 0.9})) is None and AGREE == 2
    assert play.hears(answer(3.55, **{DRINKING: 0.9})).kind == DRINKING
    assert play.hears(answer(3.58, **{DRINKING: SURE[DRINKING] - 0.01})) is None


def test_nobody_drinks_with_both_hands_in_their_lap():
    assert Play().go(4, says={DRINKING: 0.9}).judged is None
    # But where the hands can't be seen, nothing speaks against it either
    unseen = Play().go(4, left=None, right=None, says={DRINKING: 0.9}).judged
    assert unseen.kind == DRINKING and unseen.visit is None


def test_an_answer_that_is_too_old_says_nothing_of_now():
    play = Play().go(3).go(1.5, left=THERE, says={DRINKING: 0.7})
    assert play.judged is not None
    play.go(STALE - 0.2, left=THERE)
    assert play.case.latest(play.now) is not None
    play.go(0.5, left=THERE)
    assert play.case.latest(play.now) is None and play.judged is None
    assert play.case.says(DRINKING, play.now) is None


def test_an_answer_that_comes_late_is_about_when_its_pictures_were_taken():
    play = Play().go(3).go(1.0, left=THERE).go(1.0)
    # The hand is back in the lap, and it was a sip
    judged = play.hears(*(answer(at, **{DRINKING: 0.7}) for at in (3.6, 3.9)))
    assert judged.kind == DRINKING and judged.at == pytest.approx(3.9)
    play.go(LATE)  # by now it is over for too long
    late = [answer(play.now - ago, **{DRINKING: 0.7}) for ago in (1.0, 0.9)]
    assert play.hears(*late) is None
    # and one from before is never put after a later one
    before = play.case.latest(play.now)
    play.case.saw(answer(3.0, **{EATING: 0.9}))
    assert play.case.latest(play.now) is before


def test_what_it_saw_before_the_hand_came_is_not_about_the_hand():
    play = Play().go(3, left=None, right=None).go(0.3, left=THERE, says={EATING: 0.9})
    assert play.judged is None or play.judged.visit is None


# What a visit is


def test_a_hand_away_for_a_moment_is_on_the_same_visit():
    play = Play().go(1).go(1, left=THERE).go(PAUSE - 0.1).go(1, left=THERE)
    assert len(play.case.visits) == 1
    play.go(PAUSE + 0.3).go(1, left=THERE)
    assert len(play.case.visits) == 2
    # Out of sight for longer: a hand is often hidden where it is
    play = Play().go(1).go(1, left=THERE).go(UNSEEN - 0.2, left=None).go(0.5, left=THERE)
    assert len(play.case.visits) == 1
    play.go(UNSEEN + 0.3, left=None).go(0.5, left=THERE)
    assert len(play.case.visits) == 2


def test_each_hand_has_its_own():
    play = Play().go(1).go(1, left=THERE, right=THERE)
    assert {v.side for v in play.case.visits} == {"left", "right"}
    assert play.case.hands_there(play.now) == "both"
    play.go(1, left=THERE)
    assert play.case.hands_there(play.now) == "left"


def test_a_visit_that_was_told_is_told_for_as_long_as_it_is_in_the_answers():
    sure = {"says": {DRINKING: 0.7}, "span": 3.0}
    play = Play().go(3).go(1, left=THERE, **sure)
    first = play.judged.visit
    first.told = True
    play.go(1, **sure).go(0.6, left=THERE, **sure)
    assert len(play.case.visits) == 2
    assert play.judged.visit is first  # the latest three seconds still hold it
    play.go(1.2, left=THERE, **sure)
    assert play.judged.visit is play.case.visits[-1] is not first


def test_what_was_in_the_hand_is_what_was_seen_there_most():
    play = Play().go(1).go(0.3, left=THERE, thing="phone").go(0.8, left=THERE, thing="cup")
    assert play.case.visits[0].thing == "cup" and not play.case.visits[0].raised
    # In a single frame, what is eaten may be taken for a cup
    play.go(0.1, left=THERE, thing="cup", raised=True).go(0.5, left=THERE)
    assert not play.case.visits[0].raised
    play.go(0.1, left=THERE, thing="cup", raised=True).go(0.5, left=THERE)
    assert play.case.visits[0].raised


# When it can't be told what a hand is there for


def test_what_may_be_eating_drinking_or_smoking_is_told_broadly():
    unsure = {DRINKING: 0.3, EATING: 0.2, SMOKING: 0.2}
    play = Play().go(3, says={DRINKING: 0.01}).go(1.2, left=THERE, says=unsure)
    assert play.judged is None  # it may yet become clear
    play.go(0.8, left=THERE, says=unsure)
    judged = play.judged
    assert judged.kind == HAND_TO_MOUTH and judged.since == pytest.approx(3.0)
    # Smoking is never told, however sure they are
    play = Play().go(3).go(2.5, left=THERE, says={SMOKING: 0.95})
    assert play.judged.kind == HAND_TO_MOUTH


def test_a_short_visit_is_told_broadly_once_it_is_over():
    play = Play().go(3).go(1.0, left=THERE, says={SMOKING: 0.8}).go(1.2, says={SMOKING: 0.1})
    assert play.judged is None
    play.go(1.0, says={SMOKING: 0.1})
    assert play.judged.kind == HAND_TO_MOUTH and play.judged.at == pytest.approx(3.9)


def test_combing_lasts_only_while_the_hand_is_there():
    play = Play().go(3).go(1.5, left=THERE, says={COMBING: 0.9})
    assert play.judged.kind == COMBING
    assert play.go(1.0, says={COMBING: 0.9}).judged is None


def test_combing_takes_more_than_a_glimpse_of_the_hand():
    """Somebody turned the pages of a newspaper, and a hand was seen near their face once."""
    combs = {COMBING: 0.9}
    assert Play().go(3).go(0.1, left=THERE).go(1.5, left=None, says=combs).judged is None
    play = Play().go(3).go(1.0, left=THERE).go(1.0, left=None, says=combs)
    assert play.judged.kind == COMBING  # hair may hide a hand that was seen to be there


# Evidence against


def test_a_hand_long_at_the_mouth_and_nothing_like_drinking():
    play = Play().go(3).go(0.6, left=THERE, says={DRINKING: 0.02})
    assert not play.case.denies(DRINKING, play.now)  # not heard often enough
    play.go(1.5, left=THERE, says={DRINKING: 0.02})
    visit = play.case.visits[-1]
    assert len(visit.lately) == HEARD and unlike(visit, DRINKING)
    assert play.case.denies(DRINKING, play.now)
    # Once they come near it, it can't be ruled out
    play.go(0.2, left=THERE, says={DRINKING: 0.2}).go(0.6, left=THERE, says={DRINKING: 0.02})
    assert not play.case.denies(DRINKING, play.now)
    # which doesn't hold for as long as that hand stays up
    play.go(0.6, left=THERE, says={DRINKING: 0.02})
    assert play.case.visits[-1] is visit and play.case.denies(DRINKING, play.now)
    # Answers that are too old deny nothing
    play.go(STALE + 0.2, left=THERE)
    assert play.case.at_mouth(play.now) is visit and not play.case.denies(DRINKING, play.now)
    # and nothing is denied of somebody whose hands are elsewhere
    assert not Play().go(4, says={DRINKING: 0.0}).case.denies(DRINKING, 3.9)


# When to begin again with the pictures


def long_watched(**scores):
    return Play().go(4, says=scores, frames=FRAMES, span=3.0)


def test_a_hand_that_comes_up_after_a_long_nothing():
    play = long_watched(**{DRINKING: 0.05})
    assert not play.case.lost_on(play.now)
    play.go(0.1, left=THERE)
    assert play.case.lost_on(play.case.arrived)
    assert not play.go(0.1, left=THERE).case.lost_on(play.now - 0.1)  # only once


def test_what_they_begin_to_make_something_of_is_not_thrown_away():
    begun = long_watched(**{DRINKING: 0.3}).go(0.1, left=THERE)
    assert not begun.case.lost_on(begun.case.arrived)
    short = Play().go(4, says={DRINKING: 0.01}, frames=8).go(0.1, left=THERE)
    assert not short.case.lost_on(short.case.arrived)
    # nor for a hand that merely stays, or trembles, where it is
    play = long_watched(**{DRINKING: 0.05}).go(0.1, left=THERE)
    since = play.case.arrived
    play.go(3, left=lambda t: THERE + 0.1 * (round(t * 10) % 2), says={DRINKING: 0.05})
    assert play.case.arrived == since
    # A cup held before the chest comes up once more
    play.go(1, left=0.95).go(0.2, left=0.3)
    assert play.case.arrived > since


def test_memory_is_bounded():
    play = Play()
    for _ in range(40):
        play.go(1.0, left=THERE, right=THERE, says={DRINKING: 0.5}).go(1.0)
    case = play.case
    assert len(case.visits) <= 8 and len(case.answers) == AGREE
    assert all(len(trail) <= 52 for trail in case.seen.values())
