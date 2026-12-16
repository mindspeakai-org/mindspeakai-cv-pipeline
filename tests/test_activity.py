import pytest
from movement import person

from cvpipeline.activity import UNSURE, ActivityModel, Example, TrainingError, clip_label, train


def examples(move, count=10, background=False, sessions=2, **options):
    return [
        Example.from_clip(
            person(move, seed=hash_seed(move, i), **options),
            activity=move,
            background=background,
            session=(move, i % sessions),
        )
        for i in range(count)
    ]


def hash_seed(move, i):
    return sum(map(ord, move)) * 1000 + i


@pytest.fixture(scope="module")
def trained():
    return train(examples("comb") + examples("brush_teeth") + examples("still", background=True))


def says(model, **options):
    clip = Example.from_clip(person(**options), "", False, 0)
    return clip_label(model.predict(clip.features))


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
    assert report.clips == 30 and report.background_clips == 10
    assert report.correct >= 27 and report.false_alarms == 0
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
    _, report = train(examples("comb") + examples("brush_teeth") + examples("wave", count=3))
    assert any("wave was left out" in w for w in report.warnings)
    assert any("no background" in w for w in report.warnings)


def test_save_and_load(trained, tmp_path):
    model, _ = trained
    model.save(tmp_path / "model.joblib")
    assert says(ActivityModel.load(tmp_path / "model.joblib"), move="comb", seed=1) == "comb"
    model.format = -1
    model.save(tmp_path / "old.joblib")
    model.format = 1
    assert ActivityModel.load(tmp_path / "old.joblib") is None
