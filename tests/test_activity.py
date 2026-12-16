import numpy as np
import pytest
from movement import person

from cvpipeline.activity import train
from cvpipeline.classifier import (
    UNSURE,
    Classifier,
    Example,
    Prediction,
    TrainingError,
    choose_cutoff,
    clip_label,
)
from cvpipeline.features import clip_windows


def examples(move, count=10, background=False, sessions=2, **options):
    return [
        Example(
            label=move,
            session=(move, i % sessions),
            features=clip_windows(person(move, seed=hash_seed(move, i), **options)),
            background=background,
        )
        for i in range(count)
    ]


def hash_seed(move, i):
    return sum(map(ord, move)) * 1000 + i


@pytest.fixture(scope="module")
def trained():
    return train(examples("comb") + examples("brush_teeth") + examples("still", background=True))


def says(model, **options):
    return clip_label(model.predict(clip_windows(person(**options))))


def test_recognises_new_clips(trained):
    model, _ = trained
    assert says(model, move="comb", seed=1) == "comb"
    assert says(model, move="brush_teeth", seed=2, size=0.12) == "brush_teeth"
    assert says(model, move="still", seed=3) == "still"


def test_unfamiliar_movement_is_unsure(trained):
    model, _ = trained
    assert says(model, move="wave", seed=4) == UNSURE


def test_report(trained):
    _, report = trained
    assert report.tested_on == "new sessions"
    assert report.activities == 20 and report.backgrounds == 10
    assert report.recognised >= 18 and report.false_alarms == 0
    assert sum(sum(row.values()) for row in report.confusion.values()) == 30
    assert report.warnings == []


def test_one_session_is_flagged():
    _, report = train(examples("comb", sessions=1) + examples("still", background=True))
    assert report.tested_on == "new clips"
    assert "second session of comb" in report.warnings[0]


def test_too_little_data():
    with pytest.raises(TrainingError, match="something else"):
        train(examples("comb"))
    with pytest.raises(TrainingError, match="an activity"):
        train(examples("still", background=True))
    with pytest.raises(TrainingError, match="comb was left out: it has 4 clips"):
        train(examples("comb", count=4) + examples("still", background=True))
    _, report = train(examples("comb") + examples("brush_teeth") + examples("wave", count=3))
    assert any("wave was left out" in w for w in report.warnings)
    assert any("no background" in w for w in report.warnings)


def test_save_and_load(trained, tmp_path):
    model, _ = trained
    model.save(tmp_path / "model.joblib")
    assert says(Classifier.load(tmp_path / "model.joblib"), move="comb", seed=1) == "comb"
    model.format = -1
    model.save(tmp_path / "old.joblib")
    model.format = 1
    assert Classifier.load(tmp_path / "old.joblib") is None


def test_cutoff_respects_the_false_alarm_budget():
    def clip(label, confidence, background):
        example = Example(label, 0, np.zeros((1, 1)), background)
        said = Prediction("comb", confidence, {"comb": confidence}, True)
        return example, [said]

    def is_alarm(example, said):
        return example.background and said != UNSURE

    genuine = [clip("comb", 0.72, False)] * 10
    # Background that looks like combing up to 0.5: the cutoff must land above it.
    assert choose_cutoff(genuine + [clip("still", 0.5, True)] * 10, is_alarm, 0.5) == 0.7
    # Hopeless: stay as quiet as possible.
    assert choose_cutoff(genuine + [clip("still", 0.9, True)] * 10, is_alarm, 0.5) == 0.8
