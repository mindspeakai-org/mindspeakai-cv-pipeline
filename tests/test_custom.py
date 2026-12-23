"""Activities taught at home: from recorded clips to a version that monitoring can use."""

from dataclasses import replace

import numpy as np
import pytest
from acting import Pictures
from movement import person

from cvpipeline import custom
from cvpipeline.activity import Report
from cvpipeline.classifier import TrainingError
from cvpipeline.custom import NONE, ActivityModels, Taught, checks, example, teach
from cvpipeline.fusion import Paths
from cvpipeline.interactions import Interactions, Seen
from cvpipeline.movement import LEARNED
from cvpipeline.pose import Pose

IMAGE = np.zeros((720, 1280, 3), np.uint8)


def clips(move, label=None, count=10, sessions=2, background=False):
    return [
        example(person(move, seed=100 * len(move) + i), label or move, i % sessions, background)
        for i in range(count)
    ]


@pytest.fixture(scope="module")
def taught():
    return teach(
        clips("wave", "Waving goodbye")
        + clips("comb", "Combing")
        + clips("still", background=True, count=12)
    )


# The part of a clip that shows it


def test_only_the_marked_part_of_a_clip_is_kept():
    clip = person("comb", seconds=6)
    part = clip.between(1.5, 4.0)
    assert (part.frames, part.duration, part.fps) == (75, 2.5, 30)
    assert (part.pose == clip.pose[45:120]).all() and len(part.people) == len(part.hands) == 75
    assert len(part.pose_world) == 75 and clip.frames == 180
    # Marks a little outside it, as rounding makes them, are at its ends
    assert clip.between(0, 6.04).frames == 180 and clip.between(5.0, 9.0).frames == 30


def test_a_clip_is_described_as_monitoring_would_have_seen_it():
    whole = example(person("comb", seconds=5), "Combing", "a", False)
    assert whole.features.shape == (6, len(LEARNED))  # nothing before two seconds were seen
    short = example(person("comb", seconds=1.6), "Combing", "a", False)
    assert len(short.features) == 1  # but a short one is not left out for that


# Teaching and testing


def test_a_model_that_did_well_passes_its_checks(taught):
    model, report, gates = taught
    assert gates["passed"], gates
    assert model.version_id == report["version_id"] and model.version_id.startswith("activities-")
    metrics = report["selected_metrics"]
    assert metrics["names"] == ["Combing", "Waving goodbye"]
    assert metrics["clips"] == {"Combing": 10, "Waving goodbye": 10}
    assert metrics["backgrounds"] == 12 and metrics["tested_on"] == "new sessions"
    assert model.classifier.background == {"still"}


def found(clips, hits, backgrounds=20, alarms=0, tested_on="new sessions"):
    report = Report(
        tested_on, clips, hits, backgrounds, alarms, 0.5, ["A", "still"],
        {"A": {"A": hits, "still": clips - hits}, "still": {"A": alarms}}, {"A": clips}, [],
    )  # fmt: skip
    gates = checks(report, ["A"])
    assert gates["passed"] == all(check["passed"] for check in gates["checks"])
    return [check["name"] for check in gates["checks"] if not check["passed"]]


def test_what_a_model_has_to_do_to_pass():
    assert found(10, 6) == []
    assert found(10, 5) == ["recognised"]
    assert found(10, 9, backgrounds=4) == ["everyday_movement"]
    assert found(10, 9, backgrounds=0) == ["everyday_movement"]
    assert found(10, 9, alarms=1) == [] and found(10, 9, alarms=2) == ["false_alarms"]
    assert found(10, 9, tested_on="new clips") == ["another_day"]


def test_too_little_to_learn_from():
    with pytest.raises(TrainingError, match="something else"):
        teach(clips("wave"))
    with pytest.raises(TrainingError, match="at least 5"):
        teach(clips("still", background=True))
    # One sitting is enough to learn from, but not to pass
    _, _, gates = teach(clips("wave", sessions=1) + clips("still", background=True))
    assert not gates["passed"]


# Versions


def registered(models, taught, passed=True, people=(1,), clips=("c1",)):
    model, report, gates = taught
    model = replace(model, version_id=f"activities-{len(models.list_versions())}")
    report = {**report, "version_id": model.version_id}
    models.register(model, report, {**gates, "passed": passed}, clips, people, auto_activate=False)
    return model.version_id


def test_nothing_is_used_until_somebody_switches_it_on(tmp_path, taught):
    models = ActivityModels(tmp_path)
    assert models.active_version() == NONE and models.active() is None
    assert models.list_versions() == []
    first = registered(models, taught)
    assert models.active() is None and [v["active"] for v in models.list_versions()] == [False]
    models.activate(first)
    clip = example(person("wave", seed=77), "", "x", False)
    [*said] = [p.label for p in models.active().predict(clip.features)]
    assert said.count("Waving goodbye") > len(said) / 2
    models.activate(NONE)
    assert models.active() is None


def test_one_that_did_not_do_well_takes_a_second_yes(tmp_path, taught):
    models = ActivityModels(tmp_path)
    poor = registered(models, taught, passed=False)
    with pytest.raises(ValueError, match="did not pass"):
        models.activate(poor)
    assert models.active_version() == NONE
    models.activate(poor, force=True)
    assert models.active() is not None


def test_going_back_to_the_one_before(tmp_path, taught):
    models = ActivityModels(tmp_path)
    first, second = registered(models, taught), registered(models, taught)
    models.activate(first)
    models.activate(second)
    assert models.rollback() == {"previous_version": second, "active_version": first}
    assert models.rollback() == {"previous_version": first, "active_version": NONE}
    assert models.rollback()["active_version"] == NONE and models.active() is None


def test_deleting_one_that_is_in_use(tmp_path, taught):
    models = ActivityModels(tmp_path)
    first, second = registered(models, taught), registered(models, taught)
    models.activate(first)
    models.activate(second)
    assert models.delete_version(second) and models.active_version() == first
    assert not (tmp_path / second).exists() and not models.delete_version(second)
    with pytest.raises(FileNotFoundError):
        models.activate(second)


def test_nothing_somebody_taught_is_left_once_they_are_deleted(tmp_path, taught):
    models = ActivityModels(tmp_path)
    mine = registered(models, taught, people=(1,))
    both = registered(models, taught, people=(1, 2))
    theirs = registered(models, taught, people=(2,))
    models.activate(theirs)
    models.activate(both)
    assert set(models.forget_person(1)) == {mine, both}
    assert models.active_version() == theirs
    assert [v["version_id"] for v in models.list_versions()] == [theirs]
    assert not (tmp_path / mine).exists() and models.forget_person(1) == []


def test_failed_file_removal_keeps_the_model_listed_for_retry(tmp_path, taught, monkeypatch):
    models = ActivityModels(tmp_path)
    mine = registered(models, taught)

    def denied(folder, *, ignore_errors=False):
        if not ignore_errors:
            raise PermissionError(folder)

    with monkeypatch.context() as patch, pytest.raises(PermissionError):
        patch.setattr("cvpipeline.posture_train.shutil.rmtree", denied)
        models.forget_person(1)
    assert models.model_path(mine).exists()
    assert models.forget_person(1) == [mine]
    assert not models.model_path(mine).exists()


def test_a_deletion_that_was_cut_short_can_be_tried_again(tmp_path, taught, monkeypatch):
    models = ActivityModels(tmp_path)
    mine = registered(models, taught, people=(1,))

    def full(state):
        raise OSError("No space left on device")

    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(models, "_save_state", full)
        models.forget_person(1)
    assert not (tmp_path / mine).exists()  # what it learned from them is gone first
    assert models.forget_person(1) == [mine] and models.list_versions() == []


def test_one_that_learned_from_a_deleted_clip_takes_a_second_yes_too(tmp_path, taught):
    models = ActivityModels(tmp_path)
    first = registered(models, taught, clips=("c1", "c2"))
    second = registered(models, taught, clips=("c1",))
    models.activate(first)
    models.activate(second)
    [affected] = models.record_deletion(recording_id="c2")
    assert affected["version_id"] == first and not affected["active"]
    with pytest.raises(ValueError, match="Retrain"):
        models.activate(first)
    assert models.rollback()["active_version"] == NONE  # and it isn't gone back to by itself


def test_one_from_an_older_version_of_the_program_is_not_misread(tmp_path, taught, monkeypatch):
    models = ActivityModels(tmp_path)
    models.activate(registered(models, taught))
    monkeypatch.setattr(custom, "FEATURES", custom.FEATURES + 1)
    with pytest.raises(custom.Outdated, match="Train again"):
        models.active()


# In use


def watched(clip, taught, video=None):
    """What is told while a camera sees what the clip has."""
    told = Interactions(paths=Paths(objects=False, closer=False), video=video, taught=taught)
    notes = []
    for i in range(0, clip.frames, 3):  # ten a second
        points = clip.pose[i, :, [0, 1, 3]].T * [clip.width, clip.height, 1]
        x, y = points[:, 0], points[:, 1]
        box = (x.min() - 40, y.min() - 40, x.max() + 40, y.max() + 200)
        now = i / clip.fps
        notes += told.update(
            now, [], [Seen(1, "s", 0.0, box, Pose(points, now), True, False)], IMAGE, (0, 0)
        )
    told.interrupt()
    return notes, told.take_ended()


def test_somebody_doing_it_in_front_of_the_camera_is_recognised(taught):
    model = taught[0].classifier
    notes, ended = watched(person("wave", seconds=9, seed=501), model, Pictures({}))
    assert "Waving goodbye" in [note.category for note in notes if note.kind == "custom"]
    [done] = [d for d in ended if d.kind == "custom"]
    assert done.quality == "fair" and done.until - done.since > 4
    # While they sit still nothing is, nor when they do something it wasn't taught
    for move in ("still", "brush_teeth"):
        notes, _ = watched(person(move, seconds=9, seed=502), model)
        assert "custom" not in [note.kind for note in notes]


def test_the_name_is_kept_as_it_was_given(taught):
    assert isinstance(taught[0], Taught) and "Waving goodbye" in taught[1]["confusion"]
