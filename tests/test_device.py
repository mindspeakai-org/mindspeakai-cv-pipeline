import json
import subprocess
import sys

import numpy as np
import pytest
from movement import person
from test_activity import examples
from test_style import ALEX, KIM, SAM, recordings

import cvpipeline.session as session_module
from cvpipeline.bundle import Bundle, BundleError
from cvpipeline.classifier import Classifier, Example
from cvpipeline.device import run
from cvpipeline.extract import Frame
from cvpipeline.faces import Face
from cvpipeline.features import clip_windows
from cvpipeline.style import train_styles

SAMS_FACE = np.eye(128, dtype=np.float32)[0]


@pytest.fixture(scope="module")
def bundle():
    people = {"Sam": SAM, "Alex": ALEX, "Kim": KIM}
    ids = {"Sam": 1, "Alex": 2, "Kim": 3}
    combing = [e for name, style in people.items() for e in recordings(name, style)]
    activity = Classifier(
        [Example("comb", e.session, e.features) for e in combing]
        + examples("still", background=True)
    )
    styles, _, _ = train_styles(
        {"comb": [Example(str(ids[e.label]), e.session, e.features) for e in combing]}
    )
    return Bundle(activity, styles, {1: np.array([SAMS_FACE] * 5)}, {1: "Sam", 2: "Alex"})


def test_predicts_exactly_like_the_original(bundle, tmp_path):
    bundle.save(tmp_path / "b")
    copy = Bundle.load(tmp_path / "b")
    for options in ({"seed": 1}, {"seed": 2, **ALEX}, {"move": "wave"}, {"move": "still"}):
        features = clip_windows(person(**options))
        for before, after in (
            (bundle.activity.predict(features), copy.activity.predict(features)),
            (bundle.styles.predict("comb", features), copy.styles.predict("comb", features)),
        ):
            for a, b in zip(before, after, strict=True):
                assert (a.label, a.familiar) == (b.label, b.familiar)
                assert a.scores == pytest.approx(b.scores)
                assert a.strangeness == pytest.approx(b.strangeness)
    assert copy.styles.traits == bundle.styles.traits and copy.names == bundle.names
    np.testing.assert_array_equal(copy.gallery[1], bundle.gallery[1])


def test_bundle_is_private_and_can_be_copied_again(bundle, tmp_path):
    bundle.save(tmp_path / "b")
    assert all(path.stat().st_mode & 0o077 == 0 for path in (tmp_path / "b").iterdir())
    Bundle.load(tmp_path / "b").save(tmp_path / "again")
    assert Bundle.load(tmp_path / "again").names == bundle.names


def test_bad_bundles_are_explained(bundle, tmp_path):
    with pytest.raises(BundleError, match="Could not read"):
        Bundle.load(tmp_path / "missing")
    bundle.save(tmp_path / "old")
    info = json.loads((tmp_path / "old" / "bundle.json").read_text())
    (tmp_path / "old" / "bundle.json").write_text(json.dumps({**info, "format": 0}))
    with pytest.raises(BundleError, match="another version"):
        Bundle.load(tmp_path / "old")


def test_running_does_not_need_scikit_learn():
    code = "import sys, cvpipeline.device; print('sklearn' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "False"


def test_run_reports_changes(bundle, monkeypatch):
    """Sam combs their own way, then like Alex, then stops."""
    clips = [
        person(seconds=10, fps=15, seed=50, **SAM),
        person(seconds=10, fps=15, seed=51, **ALEX),
        person("still", seconds=6, fps=15, seed=5),
    ]
    frames = [
        Frame(c.pose[i], c.pose_world[i], c.hands[i], 1) for c in clips for i in range(c.frames)
    ]

    class FakeDetector:
        def detect(self, image, time_ms):
            return frames.pop(0)

        def close(self):
            pass

    class FakeReader:
        def find(self, image):
            return [Face(np.array([0, 0, image.shape[1], image.shape[0]]), None)]

        def embed(self, image, face):
            return SAMS_FACE

    monkeypatch.setattr(session_module, "Detector", FakeDetector)
    monkeypatch.setattr(session_module, "FaceReader", FakeReader)
    image = np.zeros((720, 1280, 3), np.uint8)
    events = list(run(bundle, ((round(i * 1000 / 15), image) for i in range(len(frames)))))

    seen = [(e["person"], e["activity"], e["copying"]) for e in events]
    assert ("Sam", "comb", None) in seen and ("Sam", "comb", "Alex") in seen
    assert seen.index(("Sam", "comb", None)) < seen.index(("Sam", "comb", "Alex"))
    assert seen[-1] == ("Sam", None, None)
    assert len(events) < 12
