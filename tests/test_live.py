import numpy as np
import pytest
from movement import person
from test_activity import examples

from cvpipeline.activity import UNSURE, ActivityModel
from cvpipeline.extract import Frame
from cvpipeline.live import ACTIVITY, NOBODY, NOTHING, WARMING_UP, LiveRecognizer


@pytest.fixture(scope="module")
def model():
    return ActivityModel(
        examples("comb") + examples("brush_teeth") + examples("still", background=True)
    )


def play(recognizer, clip, start=0.0):
    """Feed a clip frame by frame and collect what was said."""
    said = []
    for i in range(clip.frames):
        frame = Frame(clip.pose[i], clip.pose_world[i], clip.hands[i], 1)
        state = recognizer.add(frame, start + i / clip.fps, clip.width / clip.height)
        said.append((state.status, state.activity))
    return said


def test_announces_an_activity_and_lets_go(model):
    recognizer = LiveRecognizer(model)
    said = play(recognizer, person("comb", seconds=6, fps=15))
    assert said[0] == (WARMING_UP, None)
    assert said[-1] == (ACTIVITY, "comb")
    assert all(activity in (None, "comb") for _, activity in said)

    said = play(recognizer, person("still", seconds=6, fps=15, seed=5), start=6)
    assert said[-1] == (NOTHING, None)


def test_stays_quiet_for_stillness_and_the_unknown(model):
    assert {a for _, a in play(LiveRecognizer(model), person("still", seed=7))} == {None}
    said = play(LiveRecognizer(model), person("wave", seed=8))
    assert {a for _, a in said} == {None} and said[-1][0] == UNSURE


def test_empty_room(model):
    clip = person()
    clip.pose[:] = np.nan
    assert play(LiveRecognizer(model), clip)[-1] == (NOBODY, None)
