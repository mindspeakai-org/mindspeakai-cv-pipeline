"""Unit tests for Phase 9E learned, probabilistic, scene-cut and uncertainty components."""

import json
import numpy as np

from cvpipeline.learned_fusion import LearnedFusion, MultimodalInput, vectorise
from cvpipeline.objects import Items, Sighting
from cvpipeline.relationships import RelationshipModel, extract_features
from cvpipeline.scene_cut import SceneCutDetector
from cvpipeline.verifier import ObjectVerifier, crop_with_context, hand_proposal_box, normalised_entropy


def test_scene_cut_distinguishes_hard_cut_from_motion():
    det = SceneCutDetector()
    # Steady blue-ish frame with slight drift (simulating gentle pan/motion)
    frame_a = np.full((180, 320, 3), (180, 80, 40), dtype=np.uint8)
    frame_a[40:120, 60:140] = (200, 200, 200)
    assert not det.observe(frame_a, 0.0).is_cut
    for i in range(1, 5):
        shifted = np.roll(frame_a, i * 2, axis=1)
        assert not det.observe(shifted, i * 0.1).is_cut

    # Completely different scene (warm orange + dark bars = hard cut)
    frame_b = np.full((180, 320, 3), (30, 110, 220), dtype=np.uint8)
    frame_b[0:60, :] = (20, 20, 20)
    frame_b[120:180, 180:300] = (10, 200, 100)
    sig = det.observe(frame_b, 0.5)
    assert sig.is_cut is True
    assert sig.reason == "hard_cut"
    assert det.cuts == 1

    # Immediate identical frame must not re-fire
    assert not det.observe(frame_b, 0.6).is_cut


def test_probabilistic_objects_allows_label_correction_and_replacement():
    items = Items()
    items.probabilistic = True
    img_a = np.full((240, 320, 3), (30, 30, 180), dtype=np.uint8)
    img_b = np.full((240, 320, 3), (180, 180, 30), dtype=np.uint8)
    box = (80, 80, 160, 180)

    # Confirm initial label "phone"
    for i in range(5):
        items._begin(i * 0.2, (0.0, 0.0))
        s = Sighting(box, {"phone": 0.85}, {"phone": 0.85})
        if not items.items:
            items._start(s, img_a)
        else:
            items._see(items.items[0], s, img_a, [])
            items._confirm(items.items[0])
    assert len(items.confirmed()) == 1
    item = items.confirmed()[0]
    assert item.category == "phone"
    old_track = item.track

    # Even when at_face=True, probabilistic mode still updates evidence (never permanently frozen)
    item.at_face = True
    for i in range(5, 14):
        items._begin(i * 0.2, (0.0, 0.0))
        s = Sighting(box, {"remote": 0.92}, {"remote": 0.92})
        items._see(item, s, img_a, [])
        items._rename(item, img_a)
    assert item.category == "remote"
    assert 0.0 <= item.uncertainty <= 1.0
    assert len(item.alternatives(3)) >= 1

    # Distinct colour replacement in same box resets track identity & switches cleanly
    for i in range(14, 17):
        items._begin(i * 0.2, (0.0, 0.0))
        s = Sighting(box, {"bottle": 0.88}, {"bottle": 0.88})
        items._see(item, s, img_b, [])
        items._rename(item, img_b)
    assert item.category == "bottle"
    assert item.track != old_track


def test_verifier_helpers_and_entropy():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    crop = crop_with_context(img, (100, 80, 160, 140), pad_ratio=0.25)
    assert crop is not None and crop.shape[0] > 60 and crop.shape[1] > 60
    assert crop_with_context(img, (0, 0, 5, 5)) is None
    hb = hand_proposal_box((160, 120), 80.0, img.shape)
    assert hb[0] < 160 < hb[2] and hb[1] < 120 < hb[3]
    assert abs(normalised_entropy(np.array([1.0, 0.0, 0.0])) - 0.0) < 1e-6
    assert abs(normalised_entropy(np.array([1 / 3, 1 / 3, 1 / 3])) - 1.0) < 1e-6
    # load_default on empty directory returns None cleanly
    assert ObjectVerifier.load_default(folder=img_missing_path()) is None


def img_missing_path():
    from pathlib import Path
    return Path("/tmp/definitely-missing-phase9e-verifier-dir")


def test_relationship_features_and_model_loader(tmp_path):
    feats = extract_features(
        palm_xy=(120.0, 110.0),
        wrist_xy=(130.0, 130.0),
        body_scale=100.0,
        obj_box=(100.0, 90.0, 140.0, 130.0),
        hand_vel=(20.0, 0.0),
        obj_vel=(18.0, 0.0),
        contact_duration_s=1.2,
        obj_confidence=0.82,
        obj_observed=True,
        obj_uncertainty=0.15,
    )
    assert feats.shape == (28,)
    assert np.isfinite(feats).all()

    labels = ["no_interaction", "holding", "reaching"]
    model_path = tmp_path / "rel.json"
    model_path.write_text(
        json.dumps(
            {
                "kind": "linear",
                "labels": labels,
                "mean": [0.0] * 28,
                "std": [1.0] * 28,
                "temperature": 1.0,
                "layers": [[np.zeros((3, 28)).tolist(), [0.0, 2.0, 0.0]]],
            }
        )
    )
    model = RelationshipModel.load(model_path)
    assert model is not None
    pred = model.predict(feats)
    assert pred.relation == "holding"
    assert abs(sum(pred.scores.values()) - 1.0) < 1e-3


def test_learned_fusion_missing_modalities_and_no_hard_veto(tmp_path):
    inp = MultimodalInput(
        video_scores={"drinking": 0.85, "other": 0.15},
        move_scores={"hand_to_mouth": 0.72, "other": 0.28},
        object_probs={"phone": 0.48},  # uncertain phone must NOT cause hard veto
        object_observed=True,
        object_uncertainty=0.6,
    )
    vec = vectorise(inp)
    assert vec.shape[0] > 30 and np.isfinite(vec).all()

    labels = ["drinking", "eating", "unknown"]
    weights = np.zeros((3, vec.shape[0]))
    weights[0, 0] = 3.0  # rely on video drinking evidence
    model_path = tmp_path / "fusion.json"
    model_path.write_text(
        json.dumps(
            {
                "labels": labels,
                "mean": [0.0] * vec.shape[0],
                "std": [1.0] * vec.shape[0],
                "temperature": 1.0,
                "accept_threshold": 0.5,
                "uncertain_threshold": 0.25,
                "layers": [[weights.tolist(), [0.0, 0.0, 0.0]]],
            }
        )
    )
    fusion = LearnedFusion.load_default(model_path)
    assert fusion is not None
    pred = fusion.predict(inp)
    assert pred.activity == "drinking"
    assert pred.status == "supported"

    # Missing all modalities -> uncertain/unknown cleanly
    empty_pred = fusion.predict(MultimodalInput())
    assert empty_pred.status == "unknown"
