"""The evaluation harness must measure the product, and its candidates must change only what
they say they change."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).parents[1] / "evaluation"))

import benchmark  # noqa: E402
import conditions  # noqa: E402
import configured  # noqa: E402
import hmdb  # noqa: E402
import report  # noqa: E402
import stgcn_embed  # noqa: E402
import t1_matcher  # noqa: E402
from configured import Config  # noqa: E402
from movement import person  # noqa: E402

import cvpipeline.features as F  # noqa: E402
from cvpipeline import activity  # noqa: E402
from cvpipeline.classifier import UNSURE, Example, Prediction  # noqa: E402
from cvpipeline.features import Track, latest, windows  # noqa: E402

MOVES = ["comb", "brush_teeth", "wave", "still"]


def examples(describe=windows, left_handed=False, seeds=range(8)):
    return [
        Example(
            move,
            seed % 2,
            describe(Track.from_clip(person(move, seed=seed, left_handed=left_handed))),
            move == "still",
        )
        for move in MOVES
        for seed in seeds
    ]


def test_default_config_is_the_product():
    found = examples()
    product, _ = activity.train(found)
    model, _ = configured.train(found, Config())
    assert model.cutoffs == {"*": product.cutoff}
    test = windows(Track.from_clip(person("comb", seed=50)))
    assert [p.label for p in model.predict(test)] == [p.label for p in product.predict(test)]


def test_default_features_are_the_products():
    track = Track.from_clip(person("comb", seed=1))
    assert np.array_equal(configured.windows(track, Config()), windows(track))
    assert np.array_equal(configured.latest(track, Config()), latest(track))


@pytest.mark.parametrize(
    "config",
    [Config(), Config(angles=True), Config(temporal=True), Config(angles=True, temporal=True)],
)
def test_mirror_of_features_is_features_of_mirror_image(config):
    clip = person("comb", seconds=4, seed=3)
    clip.hands[:] = np.random.default_rng(0).uniform(0.3, 0.7, clip.hands.shape)
    as_seen = configured.windows(Track.from_clip(clip), config)
    mirrored = configured.windows(conditions.apply("mirror", clip), config)
    assert np.allclose(configured.mirror(as_seen, config.feature_names), mirrored, atol=1e-3)


@pytest.mark.parametrize("handed", ["canonical", "augment"])
def test_left_handed_people_are_recognised(handed):
    config = Config(handed=handed)
    model, _ = configured.train(examples(lambda t: configured.windows(t, config)), config)
    for move in ("comb", "brush_teeth", "wave"):
        clip = person(move, seed=60, left_handed=True)
        said = [p.label for p in model.predict(configured.windows(Track.from_clip(clip), config))]
        assert said.count(move) > len(said) / 2, (move, said)


def test_a_slower_camera_keeps_real_frames_at_their_times():
    clip = person("comb", seconds=3, seed=7)
    slow = conditions.apply("fps8", clip)
    assert np.allclose(np.diff(slow.times), 1 / 8, atol=1 / 30)
    assert slow.times[-1] == pytest.approx(Track.from_clip(clip).times[-1], abs=1 / 8)
    frames = np.round(slow.times * clip.fps).astype(int)
    assert np.array_equal(slow.pose, clip.pose[frames], equal_nan=True)


def window(scores: dict[str, float], familiar: bool = True) -> Prediction:
    return Prediction(UNSURE, max(scores.values()), scores, familiar)


@pytest.mark.parametrize(
    ("aggregate", "said"), [("vote", UNSURE), ("mean", "comb")], ids=["vote", "mean"]
)
def test_clip_decision_by_vote_or_mean(aggregate, said):
    # Two windows are sure of combing, two lean to it without reaching the cutoff.
    raw = [window({"comb": 0.9, "wave": 0.1})] * 2 + [window({"comb": 0.5, "wave": 0.5})] * 2
    config = Config(aggregate=aggregate)
    assert configured.clip_decision(raw, {"*": 0.6}, config, {"wave"}) == said


def test_clip_decision_ignores_unfamiliar_windows_when_averaging():
    raw = [window({"comb": 0.9, "wave": 0.1}), window({"comb": 0.0, "wave": 1.0}, familiar=False)]
    assert configured.clip_decision(raw, {"*": 0.4}, Config(aggregate="mean"), {"wave"}) == "comb"


# ST-GCN++ embeddings are computed elsewhere (stgcn_embed.py, with PyTorch) and joined to the
# product's windows by position, so both sides must lay the windows out identically.


@pytest.mark.parametrize("seconds", [1.0, 1.6, 2.0, 2.6, 5.3])
def test_embedded_windows_are_the_products(seconds):
    track = Track.from_clip(person("comb", seconds=seconds, seed=2))
    spans = stgcn_embed.windows_of(track.times)
    starts = configured._starts(len(F._signals(track)))
    assert len(benchmark._kept_windows(track)) == len(spans) == len(starts)
    assert np.allclose([start for start, _ in spans], track.times[0] + np.array(starts) / F.RATE)


def cached_clip(folder: Path, landmarks, ok: np.ndarray) -> hmdb.Clip:
    """A clip as extract_dataset.py and stgcn_embed.py would leave it."""
    folder.mkdir()
    landmarks.save(folder / "landmarks.npz")
    embeddings = np.where(ok[:, None], 1.0, 0.0) * np.arange(1, 257)
    np.savez(folder / "stgcn.npz", embeddings=embeddings.astype(np.float32), ok=ok)
    fields = hmdb.parse(f"{folder.name}_brush_hair_u_nm_np1_fr_goo_0", "brush_hair")
    return hmdb.Clip(
        name=folder.name,
        label="brush_hair",
        role="activity",
        usable=True,
        pose_coverage=1.0,
        hand_coverage=1.0,
        folder=folder,
        **fields,
    )


def test_no_windows_when_the_shoulders_are_never_seen(tmp_path):
    clip = person("comb", seconds=2.6, seed=4)
    clip.pose[:, 11:13, 3] = 0.0  # what the product needs for the body's scale
    cached = cached_clip(tmp_path / "hidden", clip, np.ones(2, bool))
    for name in ("stgcn", "stgcn_and_motion"):
        assert benchmark.method(name).features(cached, "full").shape == (0, 0)
    assert configured.windows(Track.from_clip(clip), Config()).shape == (0, 0)


def test_embeddings_join_the_products_windows(tmp_path):
    clip = person("comb", seconds=4, seed=5)
    count = len(stgcn_embed.windows_of(Track.from_clip(clip).times))
    cached = cached_clip(tmp_path / "seen", clip, np.ones(count, bool))
    motion = windows(Track.from_clip(clip))
    assert benchmark.method("stgcn").features(cached, "full").shape == (len(motion), 256)
    joined = benchmark.method("stgcn_and_motion").features(cached, "full")
    assert np.array_equal(joined[:, : motion.shape[1]], motion)


def test_a_kept_window_without_an_embedding_is_an_error(tmp_path):
    clip = person("comb", seconds=4, seed=6)
    ok = np.ones(len(stgcn_embed.windows_of(Track.from_clip(clip).times)), bool)
    ok[1] = False
    cached = cached_clip(tmp_path / "gap", clip, ok)
    with pytest.raises(ValueError, match="didn't embed"):
        benchmark.method("stgcn").features(cached, "full")


# The selection rule decides what may reach the product, so it is tested on made-up results.


def summary(f1: float, background: int) -> dict:
    alarms = {"background_false_alarms": [background, 100], "unknown_false_alarms": [5, 100]}
    return {"usable": {"macro_f1": f1, **alarms}}


def result_files(folder: Path, scores: dict, streams: dict) -> tuple[list[Path], list[Path]]:
    """benchmark.py and streams.py results, with only what the selection reads."""
    clips, joined = [], []
    for method, (f1, background, mirror) in scores.items():
        conditions = {
            "full": {"summary": summary(f1, background)},
            "mirror": {"summary": summary(mirror, background)},
        }
        found = {"method": method, "train_limit": None, "activities": hmdb.ACTIVITIES}
        clips.append(folder / f"dev-{method}.json")
        clips[-1].write_text(json.dumps({**found, "conditions": conditions}))
    for method, per_hour in streams.items():
        found = {"kind": "joined", "method": method, "condition": "full", "rules": None}
        joined.append(folder / f"streams-dev-{method}-full.json")
        joined[-1].write_text(json.dumps({**found, "summary": {"false_alarms_per_hour": per_hour}}))
    return clips, joined


def test_selection_follows_the_protocol(tmp_path):
    clips, joined = result_files(
        tmp_path,
        {
            "baseline": (0.10, 4, 0.06),
            "angles": (0.20, 7, 0.06),  # better, but 3 points more background alarms
            "temporal": (0.13, 5, 0.06),  # better and within the guards
            "aggregate=mean": (0.105, 4, 0.06),  # within the margin
            "handed=augment": (0.10, 4, 0.10),  # judged with mirrored clips too
        },
        {
            "baseline": 100,
            "angles": 100,
            "temporal": 119,
            "aggregate=mean": 90,
            "handed=augment": 121,
        },
    )
    table = report.selection(clips, joined)
    assert "| angles | angles | 0.200 | +0.100 | 7.0% | 5.0% | 100.0 | fail: background |" in table
    assert "temporal joins the combination" in table
    assert "aggregate=mean: within 0.01 of the baseline" in table
    assert "fail: stream" in table.split("handed=augment |")[1]
    assert "not run" in table.split("| handed=canonical |")[1].split("\n")[0]
    assert table.endswith("Combination: temporal")


def test_matcher_needs_a_clear_nearest_action():
    assert t1_matcher.read({"drink": 0.10, "eat": 0.20}, 0.138) == "drink"
    assert t1_matcher.read({"drink": 0.10, "eat": 0.11}, 0.138) == benchmark.NONE  # no margin
    assert t1_matcher.read({"drink": 0.15, "eat": 0.30}, 0.138) == benchmark.NONE  # too far
