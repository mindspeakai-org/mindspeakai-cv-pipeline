"""Activities taught at home: from recorded clips to a version that monitoring can use.

What the video model answers is made up here (`acting.answered`). How well real activities are told
apart isn't tested here; `evaluation/taught_actions.py` measures that on film clips.
"""

from dataclasses import replace

import numpy as np
import pytest
from acting import Pictures
from acting import answered as seen
from movement import person
from test_video_actions import Counting, filmed

from cvpipeline import custom
from cvpipeline.activity import Report
from cvpipeline.classifier import MIN_CLIPS, UNSURE, Example, TrainingError
from cvpipeline.custom import (
    NONE,
    OTHER,
    Activities,
    ActivityModels,
    Taught,
    alike,
    checks,
    example,
    learn,
    library,
    teach,
)
from cvpipeline.fusion import Paths
from cvpipeline.interactions import Interactions, Seen
from cvpipeline.pose import Pose
from cvpipeline.video_actions import LEAST

IMAGE = np.zeros((720, 1280, 3), np.uint8)


def clips(what, label=None, count=10, sessions=2, background=False):
    return [
        Example(label or what, i % sessions, seen(what, 100 * len(what) + i), background)
        for i in range(count)
    ]


@pytest.fixture(scope="module")
def taught():
    return teach(
        clips("wave", "Waving goodbye")
        + clips("comb", "Combing")
        + clips("still", background=True, count=12)
    )


# What a clip is learned from


def test_a_clip_is_described_by_what_the_video_model_answered_to_it(tmp_path):
    clip = person("comb", seconds=3)
    video, model = filmed(tmp_path, clip), Counting()
    whole = example(video, clip, None, "Combing", "a", False, model)
    assert (whole.label, whole.session, whole.background) == ("Combing", "a", False)
    # Fifteen pictures, and what it would answer live: nothing to the first few
    assert model.shown == 15 and whole.features.shape == (15 - (LEAST - 1), 600)
    assert whole.features.sum(axis=1) == pytest.approx(0, abs=1e-6)  # as a layer takes them
    part = example(video, clip, (1.0, 2.0), "Combing", "a", False, Counting())
    assert len(part.features) == 6 - (LEAST - 1)
    short = example(video, clip, (1.0, 1.5), "Combing", "a", False, Counting())
    assert short.features.shape == (0, 600)  # too short to say anything of


def test_the_library_is_clips_of_other_activities_as_numbers():
    others = library()
    assert len(others) > 10 and all(len(found) >= 2 * MIN_CLIPS for found in others.values())
    for found in others.values():
        assert len({clip.session for clip in found}) > len(found) / 2  # of many films
        for clip in found:
            assert (clip.label, clip.background) == (OTHER, True) and "film" in clip.session
            assert 1 <= len(clip.features) <= custom.MOMENTS and clip.features.shape[1] == 600
            assert np.isfinite(clip.features).all()


# Teaching and testing


def test_a_model_that_did_well_passes_its_checks(taught):
    model, report, gates = taught
    assert gates["passed"], gates
    assert model.version_id == report["version_id"] and model.version_id.startswith("activities-")
    metrics = report["selected_metrics"]
    assert metrics["names"] == ["Combing", "Waving goodbye"]
    assert metrics["clips"] == {"Combing": 10, "Waving goodbye": 10}
    assert metrics["recognised"] == {"Combing": 10, "Waving goodbye": 10}
    assert (metrics["backgrounds"], metrics["false_alarms"]) == (12, 0)
    films = sum(len(found) for found in library().values())
    assert (metrics["other_activities"], metrics["other_activities_taken"]) == (films, 0)
    assert metrics["tested_on"] == "new sessions" and report["warnings"] == []
    assert model.activities.background == {"still", OTHER}
    assert set(model.activities.head.kinds) == {"Combing", "Waving goodbye", "still", OTHER}


def test_each_moment_is_what_it_looks_most_like_or_nothing(taught):
    model = taught[0].activities
    [waving, still, film] = model.predict(
        np.stack([seen("wave", 7)[0], seen("still", 7)[0], library()["clap"][0].features[0]])
    )
    assert waving.label == "Waving goodbye" and waving.confidence > 0.9
    assert sum(waving.scores.values()) == pytest.approx(1)
    assert (still.label, film.label) == ("still", OTHER)
    # Between everyday movement and another activity it is still sure that it is nothing taught
    between = model.predict((seen("still", 7)[:1] + library()["clap"][0].features[:1]) / 2)[0]
    assert between.label in model.background
    assert between.confidence == pytest.approx(between.scores["still"] + between.scores[OTHER])
    # And where it is torn between two activities it says neither
    torn = replace(model, cutoff=0.99).predict((seen("wave", 7)[:1] + seen("comb", 7)[:1]) / 2)
    assert torn[0].label == UNSURE


def test_what_was_taught_is_kept_as_plain_numbers(taught):
    model = taught[0].activities
    again = Activities.from_dict(model.to_dict())
    rows = seen("comb", 3)
    assert [p.label for p in again.predict(rows)] == [p.label for p in model.predict(rows)]
    assert (again.background, again.cutoff) == (model.background, model.cutoff)
    with pytest.raises(ValueError, match="tell activities from"):
        Activities.from_dict({**model.to_dict(), "background": ["something else"]})


def found(clips, hits, backgrounds=20, alarms=0, films=100, taken=0, tested_on="new sessions"):
    table = {
        "A": {"A": hits, "still": 0, OTHER: 0, UNSURE: clips - hits},
        "still": {"A": alarms, "still": backgrounds - alarms, OTHER: 0, UNSURE: 0},
        OTHER: {"A": taken, "still": 0, OTHER: films - taken, UNSURE: 0},
    }
    counts = {"A": clips, "still": backgrounds, OTHER: films}
    for name in [name for name, count in counts.items() if not count]:
        del table[name], counts[name]
    report = Report(
        tested_on, clips, hits, backgrounds + films, alarms + taken, 0.5, list(table), table,
        counts, [],
    )  # fmt: skip
    gates = checks(report, ["A"])
    assert gates["passed"] == all(check["passed"] for check in gates["checks"])
    return [check["name"] for check in gates["checks"] if not check["passed"]]


def test_what_a_model_has_to_do_to_pass():
    assert found(10, 6) == []
    assert found(10, 5) == ["recognised"]
    # The home's own everyday movement is needed, however many films it was told from
    assert found(10, 9, backgrounds=4) == ["everyday_movement"]
    assert found(10, 9, backgrounds=0) == ["everyday_movement"]
    assert found(10, 9, alarms=1) == [] and found(10, 9, alarms=2) == ["false_alarms"]
    # Neither may be taken for an activity much, and plenty of one doesn't excuse the other
    assert found(10, 9, taken=5) == [] and found(10, 9, taken=6) == ["false_alarms"]
    assert found(10, 9, backgrounds=200, alarms=10, taken=6) == ["false_alarms"]
    assert found(10, 9, tested_on="new clips") == ["another_day"]


def test_too_little_to_learn_from():
    with pytest.raises(TrainingError, match="at least 5"):
        teach(clips("still", background=True))
    with pytest.raises(TrainingError, match="at least 5"):
        teach(clips("wave", count=4) + clips("still", background=True))
    # An activity alone is told from the films, but hasn't been tested against this home
    model, report, gates = teach(clips("wave"))
    assert [c["name"] for c in gates["checks"] if not c["passed"]] == ["everyday_movement"]
    assert model.activities.head.kinds == (OTHER, "wave") and report["selected_metrics"][
        "recognised"
    ] == {"wave": 10}
    assert {p.label for p in model.activities.predict(seen("wave", 9))} == {"wave"}
    # One sitting is enough to learn from, but not to pass
    _, _, gates = teach(clips("wave", sessions=1) + clips("still", background=True))
    assert not gates["passed"]
    # A clip nothing was seen in teaches nothing, and that is said
    empty = [Example("wave", 0, np.zeros((0, 600)), False)]
    assert "1 clips were skipped" in teach(clips("wave") + empty)[1]["warnings"][0]


# Films of the very activity that is taught


def brushing(count=8):
    """Somebody's own clips of brushing their hair: here, those of the films themselves."""
    films = library()["brush_hair"]
    mine = [Example("Brushing", i % 2, clip.features, False) for i, clip in enumerate(films)]
    return mine[:count]


def test_films_of_the_activity_being_taught_are_found():
    others = library()
    assert alike(brushing(), others) == {"brush_hair": "Brushing"}
    assert alike(clips("wave") + clips("still", background=True), others) == {}


def test_and_are_not_held_against_it():
    films = library()
    model, report, _ = teach(brushing() + clips("still", background=True))
    metrics = report["selected_metrics"]
    assert metrics["other_activities"] == sum(map(len, films.values())) - len(films["brush_hair"])
    assert "brush hair look like Brushing" in report["warnings"][0]
    assert metrics["recognised"]["Brushing"] >= 6
    # Told that those films show something else, it would have learned not to see it
    told = learn(brushing() + [clip for found in films.values() for clip in found])
    seen_as = [custom.clip_label(told.predict(clip.features)) for clip in films["brush_hair"][8:]]
    kept = [
        custom.clip_label(model.activities.predict(clip.features))
        for clip in films["brush_hair"][8:]
    ]
    assert kept.count("Brushing") > seen_as.count("Brushing")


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
    assert {p.label for p in models.active().predict(seen("wave", 77))} == {"Waving goodbye"}
    assert (tmp_path / first / "model.json").read_text().startswith("{")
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


def watched(what, taught, seconds=9):
    """What is told while a camera sees somebody of whom the video model answers as `what(t)`."""
    video = Pictures({}, lambda who, t: what(t))
    told = Interactions(paths=Paths(objects=False, closer=False), video=video, taught=taught)
    clip, notes = person("still", seconds=seconds), []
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
    model = taught[0].activities
    notes, ended = watched(lambda t: seen("wave", round(10 * t), 1)[0], model)
    assert "Waving goodbye" in [note.category for note in notes if note.kind == "custom"]
    [done] = [d for d in ended if d.kind == "custom"]
    assert (done.quality, done.source) == ("fair", "video") and done.until - done.since > 4
    # While they sit still nothing is, nor when they do something else that films show
    clap = library()["clap"][3].features
    for what in (
        lambda t: seen("still", round(10 * t), 1)[0],
        lambda t: clap[round(t) % len(clap)],
    ):
        notes, _ = watched(what, model)
        assert "custom" not in [note.kind for note in notes]


def test_the_name_is_kept_as_it_was_given(taught):
    assert isinstance(taught[0], Taught) and "Waving goodbye" in taught[1]["confusion"]
