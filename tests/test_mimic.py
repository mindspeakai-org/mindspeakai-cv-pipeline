import numpy as np
import pytest
from movement import person
from test_activity import examples
from test_live import play
from test_style import ALEX, KIM, SAM, recordings

from cvpipeline.classifier import Classifier, Example, Prediction
from cvpipeline.features import clip_windows
from cvpipeline.live import LiveRecognizer
from cvpipeline.mimic import COPYING, DIFFERENT, NO_BASELINE, OWN, UNCLEAR, judge, overall
from cvpipeline.style import Copy, Traits, differences, train_styles


def said(scores, strangeness):
    best = max(scores, key=scores.get)
    return Prediction(best, scores[best], scores, True, strangeness)


def test_copying_needs_all_the_evidence():
    clear = said({"Sam": 0.2, "Alex": 0.8}, {"Sam": 2.0, "Alex": 0.7})
    assert judge(clear, "Sam").kind == COPYING and judge(clear, "Sam").target == "Alex"
    assert judge(clear, "Alex").kind == OWN
    assert judge(clear, "Kim").kind == NO_BASELINE

    within_usual = said({"Sam": 0.2, "Alex": 0.8}, {"Sam": 0.6, "Alex": 0.5})
    assert judge(within_usual, "Sam").kind == UNCLEAR
    unlike_anyone = said({"Sam": 0.2, "Alex": 0.8}, {"Sam": 3.0, "Alex": 2.0})
    assert judge(unlike_anyone, "Sam").kind == DIFFERENT
    doubtful = said({"Sam": 0.45, "Alex": 0.55}, {"Sam": 1.1, "Alex": 0.7})
    assert judge(doubtful, "Sam").kind == UNCLEAR


def test_windows_must_agree():
    copy = said({"Sam": 0.2, "Alex": 0.8}, {"Sam": 2.0, "Alex": 0.7})
    own = said({"Sam": 0.8, "Alex": 0.2}, {"Sam": 0.5, "Alex": 2.0})
    assert overall([copy, copy, own], "Sam").kind == COPYING
    assert overall([copy, own], "Sam").kind == UNCLEAR
    assert overall([], "Sam").kind == UNCLEAR


# Sam's build is nothing like Alex's, and stays that way when copying.
SAMS_BODY = {"size": 0.13, "at": (0.4, 0.6)}


@pytest.fixture(scope="module")
def trained():
    people = [
        *recordings("Sam", {**SAM, **SAMS_BODY}),
        *recordings("Alex", ALEX),
        *recordings("Kim", KIM),
    ]
    copies = [
        Copy("Sam", "Alex", clip_windows(person(seed=900 + i, **ALEX, **SAMS_BODY)))
        for i in range(5)
    ]
    outsider = Copy("Pat", "Alex", copies[0].features)
    return train_styles({"comb": people}, {"comb": [*copies, outsider]})


def test_report_counts_copies_and_false_accusations(trained):
    _, reports, _ = trained
    report = reports["comb"]
    assert report.copies == 5  # Pat has no recordings to compare with
    assert report.copies_caught >= 4
    assert report.accused == 0


def test_live_copying(trained):
    styles, _, _ = trained
    combing = [
        Example("comb", e.session, e.features)
        for e in recordings("Sam", SAM) + recordings("Alex", ALEX)
    ]
    activity = Classifier(combing + examples("still", background=True))
    recognizer = LiveRecognizer(activity, styles)
    assert recognizer.verdict("Sam") is None
    play(recognizer, person(seconds=10, fps=15, seed=50, **SAM, **SAMS_BODY))
    assert recognizer.verdict("Sam").kind == OWN

    play(recognizer, person(seconds=10, fps=15, seed=51, **ALEX, **SAMS_BODY), start=10)
    verdict = recognizer.verdict("Sam")
    assert (verdict.kind, verdict.target) == (COPYING, "Alex")
    # The same movement from Alex is just Alex.
    assert recognizer.verdict("Alex").kind == OWN
    assert recognizer.verdict("Pat").kind == NO_BASELINE

    play(recognizer, person("still", seconds=6, fps=15, seed=5), start=20)
    assert recognizer.verdict("Sam") is None


def test_differences_name_what_changed():
    usual = Traits("right", "up and down", 1.0, 0.7, 0.5)
    target = Traits("left", "up and down", 2.0, 0.7, 0.5)
    now = Traits("left", "up and down", 1.8, 0.75, 0.5)
    assert differences(now, usual, target) == ["hand", "strokes_per_second"]
    assert differences(usual, usual, target) == []


def test_strangeness_is_about_each_person():
    [own] = {
        tuple(sorted(p.strangeness))
        for p in Classifier(recordings("Sam", SAM) + recordings("Kim", KIM)).predict(
            np.concatenate([e.features for e in recordings("Sam", SAM, count=1)])
        )
    }
    assert own == ("Kim", "Sam")
