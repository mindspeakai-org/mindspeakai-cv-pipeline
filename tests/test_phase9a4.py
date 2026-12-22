"""Phase 9A.4: what a household dataset must refuse, keep apart, forget and measure."""

import json
import subprocess
import zipfile

import pytest

from cvpipeline import doctor, models
from cvpipeline.dataset import (
    DatasetManifest,
    RecordingEntry,
    check_leakage,
    export_dataset_bundle,
    file_sha256,
    import_dataset_bundle,
    split_dataset,
)
from cvpipeline.household_eval import _Tally, choose
from cvpipeline.posture_train import BUILTIN_VERSION, ModelRegistry
from cvpipeline.scenarios import compute_coverage
from cvpipeline.video import transcode

A, B = "00000000000000aa", "00000000000000bb"


def entry(rec_id=A, **changes):
    known = dict(filename="video.mp4", sha256=rec_id, duration_s=10, consent=True)
    return RecordingEntry(**{"id": rec_id, **known, **changes})


# What must stay apart


def kinds(found):
    return {item["kind"] for item in found}


def test_unassigned_recordings_count_against_the_sealed_test():
    """They are trained on, so someone in both would be tested on data the model has seen."""
    manifest = DatasetManifest(
        recordings=[
            entry(A, participant_id="Sam", session_id="monday"),
            entry(B, participant_id="Sam", session_id="tuesday", split="test_sealed"),
        ]
    )
    assert kinds(check_leakage(manifest)["errors"]) == {"participant_leakage"}

    manifest.split_unit = "session"  # the same person on another day is allowed, and said
    found = check_leakage(manifest)
    assert found["ok"] and "same_people_tested" in kinds(found["warnings"])

    manifest.recordings[0].session_id = "tuesday"  # but never the same sitting
    assert kinds(check_leakage(manifest)["errors"]) == {"session_leakage"}


def test_splitting_by_session_keeps_a_test_of_the_same_people():
    manifest = DatasetManifest(
        recordings=[
            entry(f"{i:016x}", participant_id="Sam", session_id=f"s{i // 2}", sha256=str(i))
            for i in range(8)
        ]
    )
    for rec in manifest.recordings[:2]:
        rec.split, rec.sealed_at = "test_sealed", "2026-12-22T00:00:00+00:00"
    result = split_dataset(manifest, unit="session")
    assert result["leakage"]["ok"]
    assert [r.split == "test_sealed" for r in manifest.recordings] == [True] * 2 + [False] * 6
    with pytest.raises(ValueError):
        split_dataset(manifest, unit="room")


def test_two_people_are_enough_to_test_another_session():
    recordings = [
        {"id": A, "participant_id": "Sam", "split": "unassigned"},
        {"id": B, "participant_id": "Alex", "split": "test_sealed"},
    ]
    labels = [
        {"recording_id": B, "label": label, "start_s": i, "end_s": i + 1, "provenance": "human"}
        for i, label in enumerate(["sitting", "lying"])
    ]
    assert compute_coverage(recordings, labels, split_unit="session")["evaluation_ready"]
    assert not compute_coverage(recordings, labels)["evaluation_ready"]
    assert not compute_coverage(recordings[:1], [], split_unit="session")["evaluation_ready"]


# Bundles from outside


def bundle(tmp_path, *entries, **video):
    path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(DatasetManifest(recordings=entries).to_dict()))
        for name, data in video.items():
            archive.writestr(f"videos/{name}/video.mp4", data)
    return path


@pytest.mark.parametrize(
    "bad",
    [
        dict(rec_id="../../../etc"),
        dict(rec_id=""),
        dict(filename="../../escape.mp4"),
        dict(filename="/etc/passwd"),
        dict(consent=False),
        dict(consent="yes"),
        dict(split="secret"),
        dict(lighting=["daylight"]),
    ],
)
def test_unsafe_bundles_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        import_dataset_bundle(bundle(tmp_path, entry(**bad)), tmp_path / "videos")
    assert list((tmp_path / "videos").iterdir()) == []


@pytest.mark.parametrize("content", [b"not a zip", None])
def test_files_that_are_not_bundles_are_refused(tmp_path, content):
    path = tmp_path / "bundle.zip"
    if content:
        path.write_bytes(content)
    else:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", '{"recordings": [{"nonsense": 1}]}')
    with pytest.raises(ValueError):
        import_dataset_bundle(path, tmp_path / "videos")


def test_an_import_never_replaces_a_recording_and_is_all_or_nothing(tmp_path):
    videos = tmp_path / "videos"
    (videos / A).mkdir(parents=True)
    (videos / A / "video.mp4").write_bytes(b"mine")
    new = tmp_path / "new"
    new.write_bytes(b"new")
    good, wrong = entry(B, sha256=file_sha256(new)), entry(A)
    import_dataset_bundle(
        bundle(tmp_path, wrong, good, **{A: b"theirs", B: b"new"}), videos, frozenset({A})
    )
    assert (videos / A / "video.mp4").read_bytes() == b"mine"
    assert (videos / B / "video.mp4").read_bytes() == b"new"

    third = entry("00000000000000cc", sha256=file_sha256(new))
    with pytest.raises(ValueError, match="Checksum"):
        import_dataset_bundle(
            bundle(tmp_path, third, wrong, **{third.id: b"new", A: b"theirs"}), videos
        )
    assert sorted(p.name for p in videos.iterdir()) == [A, B]


def test_what_is_exported_can_be_imported(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"footage")
    manifest = DatasetManifest(recordings=[entry(sha256=file_sha256(video))], split_unit="session")
    path = tmp_path / "out.zip"
    export_dataset_bundle(manifest, {A: []}, path, video_paths={A: video}, include_videos=True)
    found, labels, warnings = import_dataset_bundle(path, tmp_path / "videos")
    assert found.split_unit == "session" and labels == {A: []} and warnings == []
    assert (tmp_path / "videos" / A / "video.mp4").read_bytes() == b"footage"


# Models


def test_someone_deleted_is_no_longer_named_and_their_model_not_returned_to(tmp_path):
    registry = ModelRegistry(tmp_path)
    for version, people in (("m1", ["Sam", "Alex"]), ("m2", ["Alex", "Kim"])):
        meta = {"participant_ids": people, "training_recording_ids": [], "gates": {"passed": True}}
        (tmp_path / version).mkdir()
        (tmp_path / version / "model.json").write_text("{}")
        (tmp_path / version / "report.json").write_text(
            json.dumps({"groups": dict.fromkeys(people, 5)})
        )
        state = registry._load_state()
        state["versions"][version] = meta
        registry._save_state(state)
        registry.activate(version)

    affected = registry.record_deletion(participant_id="Sam")
    assert [a["version_id"] for a in affected] == ["m1"]
    kept = "".join(p.read_text() for p in tmp_path.rglob("*.json"))
    assert "Sam" not in kept and "Alex" in kept
    assert registry.get_report("m1")["groups"].popitem()[1] == 5

    assert registry.active_version() == "m2"
    assert registry.rollback()["active_version"] == BUILTIN_VERSION  # past m1


# Scoring what is on screen


def shown(state, box=(0, 0, 10, 10)):
    return {"bbox": box, "posture": {"state": state}}


def label(name, bbox=None):
    return {"label": name, "bbox": bbox}


def test_scores_count_what_was_shown():
    tally, size = _Tally(), (100, 100)
    assert tally.add([label("sitting")], [shown("sitting")], size, "sofa")
    assert tally.add([label("sitting")], [shown("unknown")], size, "sofa")
    assert tally.add([label("sitting")], [], size, "sofa")  # nobody shown
    assert tally.add([label("lying")], [shown("sitting")], size, "bed")
    assert tally.add([label("person_absent")], [shown("standing")], size, "empty")
    assert tally.add([label("person_absent")], [], size, "empty")
    # Two people, and nothing to say which of them the label is about
    assert not tally.add([label("sitting")], [shown("sitting"), shown("lying")], size, "two")
    found = tally.report()
    assert found["presence_recall"] == 0.8 and found["false_presence"] == 0.5
    assert found["posture"]["samples"] == 4
    assert found["posture"]["per_class"]["sitting"]["recall"] == pytest.approx(1 / 3, abs=1e-3)
    assert set(found["by_scenario"]) == {"sofa", "bed"}
    assert _Tally().report()["posture"] is None


def test_a_box_says_whose_label_it_is():
    left, right = (0, 0, 40, 100), (60, 0, 100, 100)
    assert choose([left, right], label("sitting", [0.6, 0, 1, 1]), (100, 100)) == 1
    assert choose([left, right], label("sitting"), (100, 100)) is None
    assert choose([left], label("sitting"), (100, 100)) == 0
    assert choose([left], label("sitting", [0.6, 0, 1, 1]), (100, 100)) is None


# Files


def test_footage_is_cut_only_at_the_length_asked_for(tmp_path):
    source, target = tmp_path / "in.webm", tmp_path / "out.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=70",
         str(source)],
        check=True,
    )  # fmt: skip
    for limit, expected in ((60, 60), (120, 70)):
        transcode(source, target, max_seconds=limit)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
             str(target)],
            check=True, capture_output=True, text=True,
        )  # fmt: skip
        assert float(probe.stdout) == pytest.approx(expected, abs=0.3)


def test_a_damaged_model_is_found_and_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setenv("CVPIPELINE_MODELS", str(tmp_path))
    monkeypatch.setattr(doctor, "NEEDED", ("face_detector",))
    path = models.model_path("face_detector")
    assert "not downloaded" in dict((w, d) for w, _, d in doctor.checks())["model face_detector"]

    path.write_bytes(b"half a file")
    row = next(r for r in doctor.checks() if r[0] == "model face_detector")
    assert row[1] is False and "damaged" in row[2]

    monkeypatch.setattr(doctor, "ensure_model", lambda name: path.write_bytes(b"whole") and path)
    row = next(r for r in doctor.checks(download=True) if r[0] == "model face_detector")
    assert row[1] is True and path.read_bytes() == b"whole"
