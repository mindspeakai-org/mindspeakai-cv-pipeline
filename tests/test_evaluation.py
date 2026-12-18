"""The evaluation harness must measure the product, and its candidates must change only what
they say they change."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).parents[1] / "evaluation"))

import benchmark  # noqa: E402
import charades  # noqa: E402
import conditions  # noqa: E402
import configured  # noqa: E402
import hmdb  # noqa: E402
import report  # noqa: E402
import stgcn_embed  # noqa: E402
import streams  # noqa: E402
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
    spans = stgcn_embed.windows_of(Track.from_clip(landmarks).times)
    np.savez(
        folder / "stgcn.npz",
        embeddings=embeddings.astype(np.float32),
        ok=ok,
        spans=np.array(spans).reshape(-1, 2),
    )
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
        found = {
            "part": "dev",
            "method": method,
            "train_limit": None,
            "activities": hmdb.ACTIVITIES,
        }
        clips.append(folder / f"dev-{method}.json")
        clips[-1].write_text(json.dumps({**found, "conditions": conditions}))
    for method, per_hour in streams.items():
        found = {
            "part": "dev",
            "activities": hmdb.ACTIVITIES,
            "kind": "joined",
            "method": method,
            "condition": "full",
            "rules": None,
        }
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


@pytest.mark.parametrize("kind", ["clip", "stream"])
@pytest.mark.parametrize("part", ["test", None, "other"])
def test_selection_only_accepts_dev(tmp_path, kind, part):
    clips, joined = result_files(
        tmp_path,
        {"baseline": (0.1, 4, 0.1), "angles": (0.3, 4, 0.3)},
        {"baseline": 100, "angles": 100},
    )
    path = (clips if kind == "clip" else joined)[1]
    data = json.loads(path.read_text())
    if part is None:
        del data["part"]
    else:
        data["part"] = part
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="part=dev"):
        report.selection(clips, joined)


def test_selection_rejects_duplicates_and_mismatched_labels(tmp_path):
    clips, joined = result_files(tmp_path, {"baseline": (0.1, 4, 0.1)}, {"baseline": 100})
    with pytest.raises(ValueError, match="duplicate"):
        report.selection(clips * 2, joined)
    with pytest.raises(ValueError, match="duplicate"):
        report.selection(clips, joined * 2)
    data = json.loads(joined[0].read_text())
    data["activities"] = ["drink"]
    joined[0].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="incompatible"):
        report.selection(clips, joined)


def test_report_pairs_with_unlimited_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESAMPLES", 5)
    row = {
        "clip": "example",
        "source": "movie",
        "label": "eat",
        "role": "activity",
        "usable": True,
        "windows": 1,
        "closed": "eat",
        "activity_score": 1.0,
        "familiar": 1.0,
    }
    files = []
    for limit, said in [(10, "none"), (None, "eat")]:
        path = tmp_path / f"baseline-{limit}.json"
        result = {
            "part": "dev",
            "activities": ["eat"],
            "method": "baseline",
            "trained": [],
            "train_limit": limit,
            "conditions": {"full": {"outcomes": [{**row, "said": said}]}},
        }
        path.write_text(json.dumps(result))
        files.append(path)
    table = report.clips_report(files, "usable", "full")
    assert "baseline (limit 10)" in table
    assert "-1.000 [-1.000, -1.000]" in table


@pytest.mark.parametrize(
    "problem",
    ["reversed", "shifted", "missing", "width", "mask", "type", "rows", "nan", "inf", "checkpoint"],
)
def test_stale_embedding_cache(tmp_path, problem):
    clip = person("comb", seconds=4, seed=5)
    spans = np.array(stgcn_embed.windows_of(Track.from_clip(clip).times))
    ok = np.ones(len(spans), bool)
    cached = cached_clip(tmp_path / "seen", clip, ok)
    path = cached.folder / "stgcn.npz"
    with np.load(path) as source:
        data = dict(source)
    if problem == "reversed":
        data["spans"] = spans[::-1]
    elif problem == "shifted":
        data["spans"] = spans + 1 / 30
    elif problem == "missing":
        del data["spans"]
    elif problem == "width":
        data["embeddings"] = data["embeddings"][:, :-1]
    elif problem == "mask":
        data["ok"] = ok[:, None]
    elif problem == "type":
        data["ok"] = ok.astype(int)
    elif problem == "rows":
        data["embeddings"] = data["embeddings"][:-1]
    elif problem == "checkpoint":
        data["checkpoint"] = "old"
    else:
        data["embeddings"][0, 0] = float(problem)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Regenerate"):
        if problem == "checkpoint":
            stgcn_embed.load_embeddings(path, spans, "new")
        else:
            benchmark.method("stgcn_and_motion").features(cached, "full")


@pytest.mark.parametrize("start", [0, 1, 1 + 1 / 30])
def test_announcement_on_frame_boundaries_counted_once(start):
    segments = [
        streams.Segment("other", "first", 0, 0, 1),
        streams.Segment("other", "second", 0, 1 + 1 / 30, 2),
    ]
    alert = streams.Episode("drink", 0, start, 1.5)
    result = streams.score(segments, [alert], ["drink"])
    assert result["summary"]["false_alarms"] == 1
    assert result["records"][int(start > 1)]["false_alarms"] == 1


def test_adjacent_intervals_and_spanning_announcements():
    segments = [
        streams.Segment("other", "first", 0, 0, 1),
        streams.Segment("drink", "second", 0, 1, 2),
        streams.Segment("drink", "third", 0, 2, 3),
    ]
    episodes = [
        streams.Episode("drink", 0, 0, 1),
        streams.Episode("eat", 0, 1, 1.3),
        streams.Episode("drink", 0, 1.5, 2.2),
        streams.Episode("drink", 0, 2.5, 3),
    ]
    result = streams.score(segments, episodes, ["drink", "eat"])
    summary = result["summary"]
    assert summary["found"] == 2
    assert summary["false_alarms"] == summary["wrong_activity"] == 1
    assert summary["share_of_announcements_right"] == 0.5
    assert summary["other_hours"] == 1 / 3600
    assert result["records"][2]["coverage"] == pytest.approx(0.7)
    assert result["records"][2]["latency"] == 0


def test_overlapping_annotations_and_short_background_gaps():
    video = {"subject": "p", "activities": [("eat", 0.2, 2), ("drink", 1, 2.8)]}
    segments = charades.segments_of(video, 3, 0)
    summary = streams.score(segments, [streams.Episode("smoke", 0, 1, 1.2)], hmdb.ACTIVITIES)[
        "summary"
    ]
    assert summary["wrong_activity"] == 1
    assert summary["hours"] == pytest.approx(3 / 3600)
    assert summary["other_hours"] == pytest.approx(0.4 / 3600)


@pytest.mark.parametrize("condition", ["full", "fps8"])
def test_joined_duration_includes_last_frame(tmp_path, condition):
    clip = person("comb", seconds=2.6, seed=4)
    cached = cached_clip(tmp_path / "two", clip, np.ones(2, bool))
    track, placed = streams.joined([cached, cached], condition)
    assert placed[0][2] == placed[1][1] == clip.duration
    assert placed[1][2] == 2 * clip.duration
    assert np.all(np.diff(track.times) > 0)
    assert track.times[-1] < placed[1][2]


def test_empty_and_single_frame_streams(tmp_path):
    track, placed = streams.joined([], "full")
    assert not len(track.times) and not placed
    assert streams.score([], [], hmdb.ACTIVITIES)["summary"]["hours"] == 0
    clip = person("comb", seconds=2, seed=4)
    clip.pose = clip.pose[:1]
    clip.pose_world = clip.pose_world[:1]
    clip.hands = clip.hands[:1]
    clip.people = clip.people[:1]
    cached = cached_clip(tmp_path / "one", clip, np.empty(0, bool))
    track, placed = streams.joined([cached], "fps8")
    assert len(track.times) == 1
    assert placed[0][2] == 1 / clip.fps
