"""Tests for Phase 9A.2: scheduling, dataset integrity, annotations, scenarios and training."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from cvpipeline.annotations import (
    AnnotationInterval,
    export_labels_csv,
    merge_intervals,
    promote_suggestion,
    split_interval,
)
from cvpipeline.dataset import (
    DatasetManifest,
    RecordingEntry,
    affected_models_for_deletion,
    check_leakage,
    export_dataset_bundle,
    file_sha256,
    find_duplicates,
    import_dataset_bundle,
    split_dataset,
)
from cvpipeline.pose import Pose
from cvpipeline.posture_model import NAMES, NAMES_V2, PostureModel, features, features_v2
from cvpipeline.posture_train import (
    BUILTIN_VERSION,
    ModelRegistry,
    compare_and_train,
    evaluate_promotion_gates,
)
from cvpipeline.room import Room
from cvpipeline.scenarios import SCENARIOS, compute_coverage
from cvpipeline.scene import Detection, DetectorScheduler, Observation
from cvpipeline.tracking import CONFIRMED, TENTATIVE, Tracker


def _det(box=(100, 100, 200, 300), conf=0.9) -> Detection:
    return Detection(0, "person", box, conf)


def _blank(h=240, w=320, val=100) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


# --- Detector scheduling & tracking safety ---


def test_scheduler_always_runs_every_frame():
    sched = DetectorScheduler("always")
    for i in range(5):
        assert sched.decide(_blank(), i * 100).run is True


def test_scheduler_every2_and_every3_respect_cadence():
    s2 = DetectorScheduler("every_2", max_skip_ms=1000)
    assert [s2.decide(_blank(), i * 100).run for i in range(6)] == [
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    s3 = DetectorScheduler("every_3", max_skip_ms=1000)
    assert [s3.decide(_blank(), i * 100).run for i in range(7)] == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]


def test_scheduler_adaptive_triggers_on_arrival_scene_change_and_uncertainty():
    sched = DetectorScheduler("adaptive", max_skip_frames=3, max_skip_ms=1000)
    f0 = _blank()
    assert sched.decide(f0, 0).run is True

    # Identical frame with confident stable track -> skip
    assert (
        sched.decide(f0, 100, {"tracked_boxes": [(10, 10, 50, 50)], "min_confidence": 0.9}).run
        is False
    )

    # Tentative track -> force run
    d = sched.decide(f0, 200, {"tentative": 1})
    assert d.run is True and d.reason == "tentative_track"

    # Low confidence -> force run
    d = sched.decide(f0, 300, {"min_confidence": 0.4})
    assert d.run is True and d.reason == "low_confidence"

    # Motion outside tracked boxes -> force run
    f_arrive = _blank()
    f_arrive[150:220, 220:280] = 240
    d = sched.decide(f_arrive, 400, {"tracked_boxes": [(10, 10, 50, 50)], "min_confidence": 0.9})
    assert d.run is True and d.reason == "arrival_motion"

    # Bounded max age -> force run even on identical frame
    assert (
        sched.decide(
            f_arrive, 1500, {"tracked_boxes": [(10, 10, 50, 50)], "min_confidence": 0.9}
        ).run
        is True
    )


def test_tracker_predict_only_never_marks_observed_or_confirms_tentative():
    tracker = Tracker()
    tracker.update(0.0, [_det()])
    assert len(tracker.tracks) == 1 and tracker.tracks[0].state == TENTATIVE

    # Calling predict_only must not confirm tentative track or mark observed.
    tracker.predict_only(0.1)
    tracker.predict_only(0.2)
    assert tracker.tracks[0].state == TENTATIVE
    assert tracker.tracks[0].observed is False

    # Confirm with real observations, then predict_only keeps CONFIRMED without observed=True.
    tracker.update(0.3, [_det()])
    tracker.update(0.4, [_det()])
    assert tracker.tracks[0].state == CONFIRMED
    tracker.predict_only(0.5)
    assert tracker.tracks[0].state == CONFIRMED
    assert tracker.tracks[0].observed is False
    assert tracker.tracks[0].confidence is None


def test_room_does_not_verify_candidates_on_skipped_detector_frames():
    room = Room("s1")
    img = _blank(360, 640)
    # 3 real detections confirm a candidate track (not yet verified if confidence < 0.8)
    for i in range(3):
        obs = Observation(
            camera_id="c",
            frame_id=i,
            timestamp_ms=i * 100,
            source="video",
            frame_width=640,
            frame_height=360,
            people=[_det(conf=0.6)],
            objects=[],
            pets=[],
            inference_ms=10.0,
            processing_fps=10.0,
            detector_ran=True,
        )
        room.observe(obs, img)
    assert len(room.people) == 1
    person = next(iter(room.people.values()))
    assert person.verified is False
    # Skipped frame carrying forward must not mark verified or observed
    skip_obs = Observation(
        camera_id="c",
        frame_id=3,
        timestamp_ms=300,
        source="video",
        frame_width=640,
        frame_height=360,
        people=[],
        objects=[],
        pets=[],
        inference_ms=0.0,
        processing_fps=10.0,
        detector_ran=False,
        detector_reason="stable_skip",
        detector_age_ms=100,
    )
    upd = room.observe(skip_obs, img)
    assert person.verified is False
    assert person.track.observed is False
    assert upd.view["metrics"]["predicted_only"] is True
    assert upd.view["metrics"]["detector_ran"] is False


# --- Dataset management, splitting & leakage ---


def _sample_manifest() -> DatasetManifest:
    recs = [
        RecordingEntry(
            id=f"r{i}",
            filename="video.mp4",
            sha256=f"hash-{i}",
            duration_s=20.0,
            participant_id=f"p{i % 5}",
            room_id=f"room{i % 3}",
            session_id=f"sess{i}",
            scenario="standing_still",
            consent=True,
        )
        for i in range(10)
    ]
    return DatasetManifest(recordings=recs)


def test_split_reproducible_and_leak_free():
    m1 = _sample_manifest()
    m2 = _sample_manifest()
    r1 = split_dataset(m1, seed=123)
    r2 = split_dataset(m2, seed=123)
    assert [r.split for r in m1.recordings] == [r.split for r in m2.recordings]
    assert r1["leakage"]["ok"] is True
    assert r2["leakage"]["ok"] is True


def test_split_keeps_sealed_set_locked_and_prevents_participant_leakage():
    m = _sample_manifest()
    split_dataset(m, seed=7)
    sealed_before = {r.id: r.split for r in m.recordings if r.split == "test_sealed"}
    assert sealed_before

    # Add a new recording for a participant already in test_sealed -> must stay sealed!
    sealed_person = next(r.participant_id for r in m.recordings if r.split == "test_sealed")
    m.recordings.append(
        RecordingEntry(
            id="r-new-sealed",
            filename="video.mp4",
            sha256="hash-new-sealed",
            duration_s=15.0,
            participant_id=sealed_person,
            room_id="room0",
            session_id="sess-new",
            consent=True,
        )
    )
    res = split_dataset(m, seed=99, keep_sealed=True)
    assert res["leakage"]["ok"] is True
    sealed_after = {r.id for r in m.recordings if r.split == "test_sealed"}
    assert sealed_after == set(sealed_before) | {"r-new-sealed"}


def test_leakage_catches_participant_duplicate_and_consent_errors():
    m = DatasetManifest(
        recordings=[
            RecordingEntry(
                id="a",
                filename="v.mp4",
                sha256="dup",
                participant_id="p1",
                split="train",
                consent=True,
            ),
            RecordingEntry(
                id="b",
                filename="v.mp4",
                sha256="dup",
                participant_id="p1",
                split="val",
                consent=False,
            ),
        ]
    )
    leak = check_leakage(m)
    assert leak["ok"] is False
    kinds = {e["kind"] for e in leak["errors"]}
    assert "duplicate_across_splits" in kinds
    assert "participant_leakage" in kinds
    assert "missing_consent" in kinds
    assert len(find_duplicates(m)["exact"]) == 1


RID = "00000000000000a1"


def test_dataset_export_import_and_checksum_tamper_detection(tmp_path: Path):
    src = tmp_path / "r1.mp4"
    src.write_bytes(b"fake-video-bytes")
    sha = file_sha256(src)
    m = DatasetManifest(
        recordings=[
            RecordingEntry(
                id=RID,
                filename="video.mp4",
                sha256=sha,
                duration_s=5.0,
                participant_id="alice",
                room_id="living",
                consent=True,
            )
        ]
    )
    bundle = tmp_path / "bundle.zip"
    export_dataset_bundle(m, {RID: []}, bundle, video_paths={RID: src}, include_videos=True)
    imported_m, imported_anns, _ = import_dataset_bundle(bundle, tmp_path / "imported")
    assert len(imported_m.recordings) == 1
    assert imported_m.recordings[0].sha256 == sha
    assert imported_anns == {RID: []}

    # Tamper video inside zip -> must reject checksum mismatch
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bundle, "r") as zin, zipfile.ZipFile(bad_zip, "w") as zout:
        for item in zin.infolist():
            data = b"corrupted" if item.filename.startswith("videos/") else zin.read(item.filename)
            zout.writestr(item, data)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        import_dataset_bundle(bad_zip, tmp_path / "imported_bad")


# --- Annotations & scenarios ---


def test_annotation_rejects_ai_suggested_as_ground_truth():
    ann = AnnotationInterval(
        id="a1",
        recording_id="r1",
        start_s=0.0,
        end_s=2.0,
        label="sitting",
        provenance="ai_suggested",
    )
    with pytest.raises(ValueError, match="Ground-truth provenance"):
        ann.validate()


def test_annotation_split_merge_promote_and_csv_export():
    ann = AnnotationInterval(
        id="a1", recording_id="r1", start_s=0.0, end_s=4.0, label="sitting", participant_id="alice"
    )
    left, right = split_interval(ann, 2.0)
    assert left.end_s == 2.0 and right.start_s == 2.0
    assert left.annotation_version == 2

    merged = merge_intervals(left, right)
    assert merged.start_s == 0.0 and merged.end_s == 4.0

    promoted = promote_suggestion(
        {"start_s": 5.0, "end_s": 8.0, "label": "walking", "confidence": 0.8},
        recording_id="r1",
        participant_id="alice",
    )
    assert promoted.provenance == "ai_corrected"

    csv_text = export_labels_csv(
        [{"id": "r1", "filename": "clip.mp4", "participant_id": "alice", "room_id": "living"}],
        [merged.to_dict(), promoted.to_dict()],
    )
    assert "video,start,end,posture,person,room" in csv_text
    assert "clip.mp4,0.000,4.000,sitting,alice,living" in csv_text
    assert "clip.mp4,5.000,8.000,walking,alice,living" in csv_text


def test_twenty_scenarios_and_coverage():
    assert len(SCENARIOS) == 20
    cov = compute_coverage(
        recordings=[
            {
                "id": "r1",
                "participant_id": "p1",
                "room_id": "living",
                "scenario": "standing_still",
                "duration_s": 20,
            }
        ],
        annotations=[
            {
                "recording_id": "r1",
                "start_s": 0,
                "end_s": 15,
                "label": "standing",
                "provenance": "human",
                "review_status": "reviewed",
            }
        ],
    )
    assert cov["total_recordings"] == 1
    assert len(cov["missing_scenarios"]) == 19
    assert cov["training_ready"] is False
    assert cov["evaluation_ready"] is False


# --- Posture v2 features, training, calibration, gates & rollback ---


def test_features_v2_and_shipped_v1_compatibility():
    pts = np.zeros((33, 3), dtype=float)
    pts[:, 2] = 0.9
    pts[11] = [120, 120, 0.9]
    pts[12] = [180, 120, 0.9]
    pts[23] = [125, 220, 0.9]
    pts[24] = [175, 220, 0.9]
    pose = Pose(pts, 0.0)
    f1 = features(pose, (100, 100, 200, 320))
    f2 = features_v2(pose, (100, 100, 200, 320), temporal={"speed_cam_comp": 0.2})
    assert f1.shape == (len(NAMES),)
    assert f2.shape == (len(NAMES_V2),)
    assert np.isfinite(f2).all()

    shipped = Path(__file__).parents[1] / "src" / "cvpipeline" / "data" / "posture_model.json"
    if shipped.exists():
        m = PostureModel.load(shipped)
        assert m.feature_version == 1
        label, prob = m.predict(f1)
        assert label in (*m.classes, None) and 0.0 <= prob <= 1.0


def test_compare_and_train_registry_and_rollback(tmp_path: Path):
    rng = np.random.default_rng(0)
    n = 60
    x1 = np.zeros((n, len(NAMES)), dtype=float)
    x2 = np.zeros((n, len(NAMES_V2)), dtype=float)
    y = np.array(["sitting", "standing", "lying"] * (n // 3))
    groups = np.array([f"p{i % 3}" for i in range(n)])
    for idx, cls in enumerate(y):
        center = {"sitting": -2.0, "standing": 0.0, "lying": 2.0}[cls]
        x1[idx] = rng.normal(center, 0.4, size=len(NAMES))
        x2[idx] = rng.normal(center, 0.4, size=len(NAMES_V2))
    rules = [label if i % 4 else None for i, label in enumerate(y)]

    model, report = compare_and_train(x1, x2, y, groups, rules, scenarios=["sc_a"] * n)
    assert "rf_v1" in report["models"] and "hgb_v2" in report["models"]
    gates = evaluate_promotion_gates(report, leakage_ok=True)
    assert gates["passed"] is True

    reg = ModelRegistry(tmp_path / "models")
    assert reg.active_version() == BUILTIN_VERSION
    entry = reg.register(model, report, gates, ["r1"], ["p0", "p1", "p2"])
    assert entry["active"] is True
    assert reg.active_version() == model.version_id

    # Round-trip load saved JSON model
    loaded = PostureModel.load(reg.active_model_path())
    assert loaded.version_id == model.version_id

    # Deletion impact flagging
    affected = reg.record_deletion(recording_id="r1")
    assert len(affected) == 1
    assert affected_models_for_deletion(reg.list_versions(), recording_id="r1")

    # Rollback restores built-in baseline
    rolled = reg.rollback()
    assert rolled["active_version"] == BUILTIN_VERSION
    assert reg.active_version() == BUILTIN_VERSION
