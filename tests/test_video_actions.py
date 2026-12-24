"""Watching people with a video model: what it is shown of them, whose answers are whose, and what
happens when it is late or can't work."""

import json
from threading import Event

import cv2
import numpy as np
import pytest
from movement import person

from cvpipeline import video_actions
from cvpipeline.models import model_path
from cvpipeline.video_actions import (
    ABOVE,
    CROP,
    EVERY,
    FRAMES,
    GREY,
    LEAD,
    LEAST,
    LONGEST,
    MODEL,
    OTHER,
    SIZE,
    WAITING,
    Head,
    VideoModel,
    VideoReader,
    picture,
    watch,
)  # fmt: skip

SCALE = 100
OWN = (300, 150, 500, 700)  # someone's box, whose shoulders are at NECK
NECK = np.array([400.0, 250.0])
PICTURE = np.zeros((SIZE, SIZE, 3), np.uint8)


def scene(*painted, shape=(720, 1280)):
    """A black frame with coloured boxes in it."""
    image = np.zeros((*shape, 3), np.uint8)
    for (x1, y1, x2, y2), colour in painted:
        image[max(0, y1) : y2, max(0, x1) : x2] = colour
    return image


RED, BLUE = (0, 0, 255), (255, 0, 0)


# What it is shown


def test_a_square_round_the_upper_body_with_room_around_it():
    shown = picture(scene((OWN, RED)), NECK, SCALE, OWN)
    assert shown.shape == (SIZE, SIZE, 3)
    red = (shown == RED).all(axis=-1)
    side = CROP * SCALE
    # They stand in the middle of it, from a little above their box to below its edge
    columns, rows = np.flatnonzero(red.any(axis=0)), np.flatnonzero(red.any(axis=1))
    left, top = NECK[0] - side / 2, NECK[1] - ABOVE * SCALE - side / 2
    assert columns[0] == pytest.approx((300 - left) * SIZE / side, abs=2)
    assert columns[-1] == pytest.approx((500 - left) * SIZE / side, abs=2)
    assert rows[0] == pytest.approx((150 - top) * SIZE / side, abs=2) and rows[-1] == SIZE - 1


@pytest.mark.parametrize("size", [0.5, 1.5])
def test_somebody_further_away_is_shown_as_large(size):
    near = picture(scene((OWN, RED)), NECK, SCALE, OWN)
    box = tuple(int(v * size) for v in OWN)
    frame = scene((box, RED), shape=(int(720 * size), int(1280 * size)))
    far = picture(frame, NECK * size, SCALE * size, box)
    assert np.abs(near.astype(int) - far).mean() < 3


def test_at_the_edge_of_the_picture_the_square_moves_inside():
    own = (0, 0, 120, 500)
    shown = picture(scene((own, RED)), np.array([30.0, 60.0]), SCALE, own)
    red = (shown == RED).all(axis=-1)
    assert red[0, 0] and not (shown == GREY).any()  # nothing was made up for what is outside


def test_a_person_too_small_to_see_is_not_shown():
    assert picture(scene(), NECK, 15, OWN) is None
    assert picture(np.zeros((60, 60, 3), np.uint8), np.array([30, 30]), 40, (0, 0, 60, 60)) is None


def test_whoever_is_beside_them_is_painted_over():
    beside = (450, 100, 640, 700)
    frame = scene((beside, BLUE), (OWN, RED))
    shown = picture(frame, NECK, SCALE, OWN, [beside])
    assert not (shown[:, :, 0] > 200).any()  # none of the other's blue
    assert (shown == GREY).all(axis=-1).any() and (shown == RED).all(axis=-1).any()
    assert (frame == scene((beside, BLUE), (OWN, RED))).all()  # the frame itself is untouched
    # Somebody further off changes nothing
    far = [(900, 100, 1100, 700)]
    assert (picture(frame, NECK, SCALE, OWN, far) == picture(frame, NECK, SCALE, OWN)).all()


def test_two_people_who_cannot_be_told_apart_are_not_shown():
    assert picture(scene((OWN, RED)), NECK, SCALE, OWN, [(320, 160, 520, 700)]) is None
    assert picture(scene(), NECK, SCALE, (900, 0, 1000, 100), [(320, 160, 520, 700)]) is None


# What it makes of that


def test_our_own_layer_answers_only_what_it_was_taught():
    head = Head.load()
    scores = head.scores(np.random.default_rng(0).normal(size=600))
    assert set(scores) == {
        "drinking", "eating", "smoking", "combing_hair", "waving", "pouring", OTHER,
    }  # fmt: skip
    assert sum(scores.values()) == pytest.approx(1)
    again = Head.from_dict(json.loads(json.dumps(head.to_dict())))
    assert again.scores(np.arange(600) / 100) == pytest.approx(head.scores(np.arange(600) / 100))


def test_a_layer_for_another_model_is_refused():
    found = Head.load().to_dict()
    with pytest.raises(ValueError, match="another video model"):
        Head.from_dict({**found, "model": "x3d"})
    with pytest.raises(ValueError, match="another video model"):
        Head.from_dict({**found, "weights": [row[:400] for row in found["weights"]]})


class Model:
    """Answers with the brightness of the picture, and notes what it was shown."""

    labels = tuple(f"class {i}" for i in range(600))

    def __init__(self, fails_at=None, gate=None):
        self.head = self
        self.shown, self.streams = [], []
        self.fails_at, self.gate = fails_at, gate

    def step(self, stream, image):
        if self.gate is not None:
            self.gate.wait(5)
        if len(self.shown) == self.fails_at:
            raise RuntimeError("out of order")
        self.shown.append(int(image[0, 0, 0]))
        self.streams.append(stream)
        logits = np.zeros(600)
        logits[int(image[0, 0, 0])] = 9
        return logits

    def scores(self, logits):
        kind = int(np.argmax(logits))
        return {"drinking": float(kind == 1), OTHER: float(kind != 1)}


def shades(value):
    return np.full((SIZE, SIZE, 3), value, np.uint8)


def until(condition):
    """Wait for the reader's own thread, for at most a few seconds."""
    for _ in range(500):
        if condition():
            return
        Event().wait(0.01)
    raise AssertionError("it never happened")


def test_an_answer_says_when_what_it_saw_was():
    reader = VideoReader(Model, background=False)
    for i in range(LEAST - 1):
        reader.show("a", i / 5, shades(1))
    assert reader.answer("a") is None  # too little to go by
    reader.show("a", (LEAST - 1) / 5, shades(1))
    answer = reader.answer("a")
    assert (answer.began, answer.at, answer.frames) == (0, (LEAST - 1) / 5, LEAST)
    assert answer.scores["drinking"] == 1 and answer.top[0][0] == "class 1"
    assert len(answer.top) == 3 and answer.top[0][1] > 0.9
    for i in range(LEAST, 40):
        reader.show("a", i / 5, shades(1))
    answer = reader.answer("a")
    assert answer.frames == FRAMES and answer.at - answer.began == pytest.approx(3.0)


def test_nobodys_pictures_are_mixed_with_somebody_elses():
    model = Model()
    reader = VideoReader(lambda: model, background=False)
    for i in range(8):
        reader.show("drinks", i / 5, shades(1))
        reader.show("does not", i / 5 + 0.01, shades(2))
    assert reader.answer("drinks").scores["drinking"] == 1
    assert reader.answer("does not").scores["drinking"] == 0
    assert reader.answer("nobody") is None
    mine, theirs = set(map(id, model.streams[::2])), set(map(id, model.streams[1::2]))
    assert len(mine) == len(theirs) == 1 and mine != theirs


def test_begun_again_with_somebody_nothing_from_before_counts():
    reader = VideoReader(Model, background=False)
    for i in range(8):
        reader.show("a", i / 5, shades(1))
    reader.forget("a")
    assert reader.answer("a") is None
    for i in range(8, 8 + LEAST):
        reader.show("a", i / 5, shades(2))
    answer = reader.answer("a")
    assert (answer.began, answer.frames) == (8 / 5, LEAST) and answer.scores["drinking"] == 0


def test_following_people_never_waits_for_it():
    gate = Event()
    model = Model(gate=gate)
    reader = VideoReader(lambda: model)
    for i in range(3 * WAITING):
        reader.show("a", i / 5, shades(1))  # returns although nothing is looked at yet
    assert reader.waiting <= WAITING and reader.left_out >= 2 * WAITING - 1
    assert reader.answer("a") is None
    # Whom it is told to forget while it works gets no answer from what it was at
    reader.forget("a")
    assert reader.waiting == 0
    reader.show("b", 100.0, shades(2))
    gate.set()
    until(lambda: len(model.shown) == 2)
    reader.close()
    assert model.shown[-1] == 2 and reader.answer("a") is None
    reader.show("b", 101.0, shades(2))  # closed: nothing more is looked at
    assert reader.waiting == 0


def test_the_model_is_loaded_once_and_only_when_there_is_something_to_see():
    made = []

    def create():
        made.append(Model())
        return made[-1]

    reader = VideoReader(create, background=False)
    assert not reader.loaded and not made
    for who in ("a", "b", "a"):
        reader.show(who, 0.0, shades(1))
    assert reader.loaded and len(made) == 1
    assert reader.shown == 3 and reader.took > 0


@pytest.mark.parametrize("background", [False, True])
def test_a_model_that_cannot_be_loaded_says_why_and_is_not_tried_again(background):
    tried = []

    def broken():
        tried.append(True)
        raise OSError("no such file")

    reader = VideoReader(broken, background)
    for i in range(20):
        reader.show("a", i / 5, shades(1))
        until(lambda: reader.problem is not None)
    assert reader.problem == "no such file" and len(tried) == 1
    assert reader.answer("a") is None and not reader.loaded and reader.waiting == 0
    reader.close()


def test_a_model_that_breaks_while_it_works_leaves_no_answers():
    reader = VideoReader(lambda: Model(fails_at=7), background=False)
    for i in range(10):
        reader.show("a", i / 5, shades(1))
    assert reader.problem == "out of order" and reader.answer("a") is None


def test_answers_that_are_not_numbers_are_a_failure():
    class Broken(Model):
        def step(self, stream, image):
            return np.full(600, np.nan)

    reader = VideoReader(Broken, background=False)
    reader.show("a", 0.0, shades(1))
    assert "no numbers" in reader.problem


@pytest.mark.skipif(not model_path(MODEL).exists(), reason="the video model isn't downloaded")
# A recorded clip


def filmed(folder, clip):
    """A video as long as a made-up clip, every frame a shade lighter than the one before."""
    path = folder / "video.mp4"
    size = (clip.width, clip.height)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), clip.fps, size)
    for index in range(clip.frames):
        video.write(np.full((clip.height, clip.width, 3), index, np.uint8))
    video.release()
    return path


class Counting:
    """Answers with how many pictures it has been shown, and notes how light each was."""

    def __init__(self):
        self.light = []

    @property
    def shown(self):
        return len(self.light)

    def step(self, stream, image):
        assert image.shape == (SIZE, SIZE, 3)
        self.light.append(float(image.mean()))
        logits = np.zeros(600)
        logits[self.shown] = 9
        return logits


def test_a_recorded_clip_is_shown_as_somebody_in_front_of_a_camera_is(tmp_path):
    clip, model = person("comb", seconds=3), Counting()
    times, answers = watch(filmed(tmp_path, clip), clip, model)
    # Fifteen pictures, and no answer to the first few: it is never asked that early live
    assert times == pytest.approx(np.arange(LEAST - 1, 15) * EVERY) and answers.shape[1] == 600
    # The frame of that moment: the video's own coding makes each a few shades darker
    assert model.light == pytest.approx(clip.fps * np.arange(15) * EVERY, abs=4)
    assert answers.argmax(axis=1).tolist() == list(range(LEAST, 16))  # one look, all of it


def test_only_the_part_of_a_clip_that_shows_something_is_watched(tmp_path):
    clip, model = person("comb", seconds=3), Counting()
    times, answers = watch(filmed(tmp_path, clip), clip, model, (1.0, 2.0))
    assert times == pytest.approx(1 + np.arange(LEAST - 1, 6) * EVERY) and len(answers) == 2
    assert model.light == pytest.approx(clip.fps * (1 + np.arange(6) * EVERY), abs=4)


def test_a_long_clip_is_watched_in_looks_as_long_as_live_ones(tmp_path):
    clip, model = person("comb", seconds=8), Counting()
    times, answers = watch(filmed(tmp_path, clip), clip, model)
    pictures = round(LONGEST / EVERY)  # in the first look
    # The next begins with the last LEAD pictures again, the newest of them the one it is at
    assert model.shown == 40 + LEAD - 1
    assert model.light[pictures : pictures + LEAD] == pytest.approx(
        clip.fps * np.arange(pictures - LEAD + 1, pictures + 1) * EVERY, abs=4
    )
    # and has nothing to say until it has seen LEAST of them
    quiet = pictures + np.arange(LEAST - LEAD)
    assert times == pytest.approx(np.delete(np.arange(LEAST - 1, 40), quiet - (LEAST - 1)) * EVERY)
    assert len(answers) == len(times)


def test_a_clip_nobody_is_seen_in_or_that_is_gone_shows_nothing(tmp_path):
    clip, model = person("comb", seconds=2), Counting()
    clip.pose[:] = np.nan
    times, answers = watch(filmed(tmp_path, clip), clip, model)
    assert (len(times), answers.shape, model.shown) == (0, (0, 600), 0)
    times, answers = watch(tmp_path / "gone.mp4", person("comb", seconds=2), model)
    assert (len(times), answers.shape, model.shown) == (0, (0, 600), 0)


def test_the_real_model_watches_a_stream():
    model = VideoModel()
    random = np.random.default_rng(0)
    film = [random.integers(0, 255, (SIZE, SIZE, 3), np.uint8) for _ in range(FRAMES + 4)]
    stream = video_actions.Stream()
    first = [model.step(stream, image) for image in film]
    assert all(answer.shape == (600,) and np.isfinite(answer).all() for answer in first)
    # What it keeps of the past is bounded, and is each stream's own
    assert len(stream.averaged) == FRAMES
    other = video_actions.Stream()
    again = []
    for image in film:
        again.append(model.step(other, image))
        model.step(stream, shades(255))
    assert np.allclose(first, again, atol=1e-4)
    assert len(model.labels) == 600 and "drinking shots" in model.labels
