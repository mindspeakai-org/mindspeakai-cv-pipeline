import numpy as np
import pytest
from movement import person

from cvpipeline.classifier import UNSURE, Example, clip_label
from cvpipeline.features import clip_windows
from cvpipeline.style import StyleModel, describe, style_features, train_styles

SAM = {"speed": 1.0}
ALEX = {"speed": 1.7, "slant": 0.2}
KIM = {"left_handed": True}


def recordings(name, style, count=8, sessions=2):
    return [
        Example(
            name, (name, i % sessions), clip_windows(person(seed=ord(name[0]) * 100 + i, **style))
        )
        for i in range(count)
    ]


@pytest.fixture(scope="module")
def trained():
    people = recordings("Sam", SAM) + recordings("Alex", ALEX) + recordings("Kim", KIM)
    return train_styles({"comb": people, "wave": recordings("Sam", SAM)})


def whose(model, **options):
    return clip_label(model.predict("comb", clip_windows(person(**options))))


def test_names_the_person_from_movement(trained):
    model, reports, _ = trained
    assert whose(model, seed=1, **SAM) == "Sam"
    assert whose(model, seed=2, **ALEX) == "Alex"
    assert whose(model, seed=3, **KIM) == "Kim"
    report = reports["comb"]
    assert report.tested_on == "new sessions" and report.clips == 24
    assert report.recognised >= 21 and report.mistaken == 0


def test_unfamiliar_style_is_unsure(trained):
    assert whose(trained[0], seed=4, speed=3.5, slant=0.3) == UNSURE


def test_activity_with_one_person_is_left_out(trained):
    model, reports, left_out = trained
    assert "from each of 2 people" in left_out["wave"]
    assert "wave" not in reports
    assert model.predict("wave", clip_windows(person("wave"))) is None


def test_build_is_not_part_of_style():
    clip = person()
    taller = person()
    # Same movement with the head higher and the forearms longer.
    taller.pose[:, 0, 1] -= 0.06
    taller.pose[:, [13, 14], 1] -= 0.04
    plain, changed = clip_windows(clip), clip_windows(taller)
    assert np.abs(plain - changed).max() > 0.1
    np.testing.assert_allclose(style_features(plain), style_features(changed), atol=1e-3)


def test_one_session_is_flagged():
    people = recordings("Sam", SAM, sessions=1) + recordings("Alex", ALEX)
    _, reports, _ = train_styles({"comb": people})
    assert reports["comb"].tested_on == "new clips" and reports["comb"].warnings


def test_traits():
    sam, kim = describe(clip_windows(person(**SAM))), describe(clip_windows(person(**KIM)))
    assert sam.hand == "right" and kim.hand == "left"
    assert sam.direction == "up and down"
    assert sam.strokes_per_second == pytest.approx(0.9, abs=0.3)
    assert sam.stroke_length == pytest.approx(0.7, abs=0.1)
    assert describe(clip_windows(person("still"))).strokes_per_second is None


def test_save_and_load(trained, tmp_path):
    trained[0].save(tmp_path / "style.joblib")
    assert whose(StyleModel.load(tmp_path / "style.joblib"), seed=1, **SAM) == "Sam"
