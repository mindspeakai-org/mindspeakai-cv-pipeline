import itertools
import json
import math

import cv2
import numpy as np
import pytest

import cvpipeline.device as device
import cvpipeline.scene as scene
from cvpipeline.device import benchmark_scene, camera_images, video_images, watch_camera
from cvpipeline.scene import (
    LABELS,
    DetectorError,
    FrameRate,
    Scene,
    SceneDetector,
    camera_status,
    decode,
    decode_queries,
    split,
    weak_candidates,
)

SIZE = 416
CELLS, STRIDES = scene._grid(SIZE)


def output(*boxes):
    """Raw rows as YOLOX writes them, for boxes given as (label, x_min, y_min, x_max, y_max,
    objectness, class score) in the model's input pixels. Each box takes its own row."""
    rows = np.zeros((len(CELLS), 5 + len(LABELS)), dtype=np.float32)
    for row, (label, x1, y1, x2, y2, objectness, score) in enumerate(boxes):
        stride = STRIDES[row, 0]
        rows[row, :2] = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) / stride - CELLS[row]
        rows[row, 2:4] = np.log([(x2 - x1) / stride, (y2 - y1) / stride])
        rows[row, 4] = objectness
        rows[row, 5 + LABELS.index(label)] = score
    return rows


def found(*boxes, scale=1.0, frame=(SIZE, SIZE), minimum=0.35, weak=None):
    return decode(output(*boxes), CELLS, STRIDES, scale, frame, minimum, weak)


def test_empty_scene():
    assert found() == []
    assert split([]) == ([], [], [])


def test_one_person():
    [person] = found(("person", 100, 50, 200, 350, 0.95, 0.98))
    assert person.label == "person" and person.class_id == 0
    assert person.bbox == (100, 50, 200, 350)
    assert person.confidence == pytest.approx(0.95 * 0.98, abs=1e-3)


def test_several_people_and_one_seen_twice():
    people = found(
        ("person", 20, 40, 120, 400, 0.9, 0.9),
        ("person", 22, 38, 122, 398, 0.8, 0.9),  # the first person again, a little weaker
        ("person", 250, 60, 350, 410, 0.9, 0.8),
        ("person", 300, 100, 400, 200, 0.9, 0.7),  # partly in front of the third
    )
    assert [p.bbox for p in people] == [
        (20, 40, 120, 400),
        (250, 60, 350, 410),
        (300, 100, 400, 200),
    ]
    assert [p.confidence for p in people] == sorted((p.confidence for p in people), reverse=True)


def test_people_objects_and_pets_from_one_pass():
    everything = found(
        ("person", 100, 50, 220, 380, 0.9, 0.9),
        ("cup", 180, 150, 210, 190, 0.8, 0.9),  # held in front of the person: both are kept
        ("couch", 0, 200, 300, 400, 0.9, 0.8),
        ("cat", 320, 300, 400, 380, 0.9, 0.9),
        ("car", 300, 20, 400, 80, 0.9, 0.9),  # not in a home: dropped
    )
    people, objects, pets = split(everything)
    assert [p.label for p in people] == ["person"]
    assert sorted(o.label for o in objects) == ["couch", "cup"]
    assert [p.label for p in pets] == ["cat"]
    assert "car" in {d.label for d in everything}


def test_an_animal_taken_for_both_a_cat_and_a_dog_is_one_pet():
    pets = split(
        found(
            ("dog", 100, 100, 300, 300, 0.9, 0.8),
            ("cat", 102, 101, 301, 299, 0.9, 0.6),  # the same animal, less sure it's a cat
            ("cat", 320, 300, 400, 380, 0.9, 0.9),  # another animal
            ("dog", 150, 150, 350, 350, 0.9, 0.7),  # a second dog, half overlapping the first
        )
    )[2]
    assert [(p.label, p.bbox) for p in pets] == [
        ("cat", (320, 300, 400, 380)),
        ("dog", (100, 100, 300, 300)),
        ("dog", (150, 150, 350, 350)),
    ]


def test_people_on_a_tv_screen_are_not_in_the_room():
    people, objects, pets = split(
        found(
            ("tv", 100, 50, 400, 250, 0.9, 0.9),
            ("person", 150, 80, 220, 230, 0.9, 0.9),  # an actor on the screen
            ("person", 180, 40, 300, 400, 0.9, 0.8),  # someone standing in front of it
            ("cat", 300, 120, 380, 240, 0.9, 0.9),  # a cat in a cat house taken for a TV
        )
    )
    assert [p.bbox for p in people] == [(180, 40, 300, 400)]
    assert [p.bbox for p in pets] == [(300, 120, 380, 240)]
    assert [o.label for o in objects] == ["tv"]
    # Without a TV the same people are in the room.
    assert len(split(found(("person", 150, 80, 220, 230, 0.9, 0.9)))[0]) == 1


def test_weak_detections_are_left_out():
    assert found(("person", 100, 50, 200, 350, 0.5, 0.6)) == []  # 0.30
    assert len(found(("person", 100, 50, 200, 350, 0.5, 0.6), minimum=0.25)) == 1


def test_weak_people_for_a_tracker_change_nothing_reported():
    boxes = [
        ("person", 20, 40, 120, 400, 0.9, 0.9),
        ("person", 30, 50, 125, 390, 0.5, 0.5),  # 0.25, the first person again
        ("person", 250, 60, 350, 410, 0.5, 0.4),  # 0.20, half hidden behind a sofa
        ("person", 380, 60, 410, 120, 0.3, 0.3),  # 0.09, too weak even for a tracker
        ("cup", 200, 200, 220, 230, 0.5, 0.4),  # 0.20: only people are kept weak
        ("cup", 300, 300, 330, 330, 0.9, 0.9),
    ]
    strong = found(*boxes)
    both = found(*boxes, weak=0.1)
    assert [d for d in both if d.confidence >= 0.35] == strong
    weak = weak_candidates(both, 0.35, split(strong)[1])
    assert [d.bbox for d in weak] == [(250, 60, 350, 410)]  # the duplicate was merged away


def test_a_weak_person_just_under_the_line_is_not_reported():
    both = found(("person", 20, 40, 120, 400, 0.5913, 0.5913), weak=0.1)  # 0.34964
    assert len(both) == 1 and both[0].confidence < 0.35
    assert found(("person", 20, 40, 120, 400, 0.5913, 0.5913)) == []


def test_weak_people_on_a_tv_screen_are_left_out():
    boxes = [("tv", 100, 50, 400, 250, 0.9, 0.9), ("person", 150, 80, 220, 230, 0.5, 0.4)]
    everything = found(*boxes, weak=0.1)
    _, objects, _ = split([d for d in everything if d.confidence >= 0.35])
    assert weak_candidates(everything, 0.35, objects) == []


def test_scenes_hand_weak_people_to_trackers_only():
    camera = Scene(
        Fixed(("person", 10, 10, 50, 90, 0.9, 0.9), ("person", 80, 10, 120, 90, 0.5, 0.4)),
        "hall",
    )
    seen = camera.observe(np.zeros((120, 160, 3), np.uint8), 0)
    assert [p.bbox for p in seen.people] == [(10, 10, 50, 90)]
    assert [p.bbox for p in seen.weak_people] == [(80, 10, 120, 90)]
    assert "weak_people" not in seen.to_dict()
    assert len(seen.to_dict()["people"]) == 1


def test_boxes_are_in_frame_pixels_and_clipped():
    # A 640 x 480 frame is shrunk by 0.65 to fit 416 pixels.
    scale = SIZE / 640
    [inside, edge] = found(
        ("person", 65, 65, 130, 260, 0.9, 0.9),
        ("person", 300, 200, 414, 360, 0.9, 0.8),  # runs past the bottom of the frame
        scale=scale,
        frame=(640, 480),
    )
    assert inside.bbox == (100, 100, 200, 400)
    x1, y1, x2, y2 = edge.bbox
    assert (x2, y2) == (637, 480) and 0 <= x1 < x2 and 0 <= y1 < y2
    for box in (inside.bbox, edge.bbox):
        assert all(isinstance(v, int) for v in box)


def test_household_categories_are_supported():
    asked = {"chair", "couch", "bed", "dining table", "tv", "laptop", "cell phone", "remote"}
    asked |= {"keyboard", "mouse", "bottle", "cup", "bowl", "book", "backpack", "handbag"}
    asked |= {"fork", "spoon", "knife", "refrigerator", "microwave", "oven"}
    assert asked <= scene.HOUSEHOLD
    assert scene.PETS == {"cat", "dog"}
    assert not {"person", "cat", "dog", "car", "bird", "traffic light"} & scene.HOUSEHOLD


class Fixed:
    """Stands in for the detector, always finding the same things."""

    model, input_size, min_confidence, weak_people = "fixed", SIZE, 0.35, 0.1
    weak_objects = 0.2

    def __init__(self, *boxes):
        self.boxes = boxes

    def detect(self, bgr, weak_people=None, weak_objects=None):
        return found(*self.boxes, weak=weak_people)


def test_observations_keep_their_frame_and_time():
    camera = Scene(
        Fixed(("person", 10, 10, 50, 90, 0.9, 0.9), ("dog", 60, 60, 99, 99, 0.9, 0.9)), "hall"
    )
    first = camera.observe(np.zeros((120, 160, 3), np.uint8), 1_766_102_400_000)
    second = camera.observe(np.zeros((120, 160, 3), np.uint8), 1_766_102_400_100)
    assert (first.frame_id, second.frame_id) == (0, 1)
    message = json.loads(json.dumps(second.to_dict()))
    assert message["type"] == "observation"
    assert message["camera_id"] == "hall" and message["source"] == "camera"
    assert message["timestamp_ms"] == 1_766_102_400_100
    assert (message["frame_width"], message["frame_height"]) == (160, 120)
    assert message["people"] == [
        {"class_id": 0, "label": "person", "bbox": [10, 10, 50, 90], "confidence": 0.81}
    ]
    assert [p["label"] for p in message["pets"]] == ["dog"] and message["objects"] == []
    assert set(message["metrics"]) >= {"inference_ms", "processing_fps"}
    assert message["metrics"]["detector_ran"] is True


def test_camera_status_messages():
    assert camera_status("hall", "paused", 5) == {
        "type": "status",
        "camera_id": "hall",
        "camera_status": "paused",
        "timestamp_ms": 5,
    }
    with pytest.raises(ValueError):
        camera_status("hall", "asleep", 5)


def test_frame_rate():
    rate = FrameRate(seconds=3)
    assert rate.tick(10.0) is None
    assert [rate.tick(10 + i / 10) for i in range(1, 6)][-1] == 10.0
    assert rate.tick(20.0) is None  # an old burst doesn't count


@pytest.fixture(scope="module")
def detector():
    return SceneDetector()


def test_the_real_model_finds_nothing_in_an_empty_frame(detector):
    for shape in ((480, 640, 3), (720, 405, 3), (1, 1, 3)):
        assert detector.detect(np.full(shape, 128, np.uint8)) == []
    noise = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    for detection in detector.detect(noise):  # whatever it imagines, the boxes are sound
        x1, y1, x2, y2 = detection.bbox
        assert 0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 240
        assert detection.confidence >= scene.MIN_CONFIDENCE


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((0, 10, 3), np.uint8),
        np.zeros((10, 10), np.uint8),
        np.zeros((10, 10, 4), np.uint8),
        np.zeros((10, 10, 3), np.float32),
        None,
    ],
)
def test_refuses_what_is_not_an_image(detector, image):
    with pytest.raises(ValueError):
        detector.detect(image)


def test_loading_failures(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        SceneDetector("yolo_huge")
    with pytest.raises(ValueError):
        SceneDetector(input_size=400)
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    monkeypatch.setattr(scene, "ensure_model", lambda name: broken)
    with pytest.raises(DetectorError):
        SceneDetector()

    def offline(name):
        raise OSError("no network")

    monkeypatch.setattr(scene, "ensure_model", offline)
    with pytest.raises(DetectorError, match="no network"):
        SceneDetector()


def test_the_model_can_run_at_another_size():
    small = SceneDetector(input_size=320)
    assert small.input_size == 320 and small.detect(np.zeros((240, 320, 3), np.uint8)) == []


@pytest.fixture
def video(tmp_path):
    """Two seconds at 30 frames a second."""
    path = tmp_path / "room.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
    for i in range(60):
        writer.write(np.full((120, 160, 3), i * 4, np.uint8))
    writer.release()
    return path


def test_recorded_video_keeps_its_own_times(video):
    times = [time_ms for time_ms, _ in video_images(video, rate=10)]
    assert times == [round(i * 100) for i in range(20)]
    seen = list(device.watch_video(Scene(Fixed(), "room", "video"), video_images(video, 10)))
    assert [m["timestamp_ms"] for m in seen] == times
    assert [m["frame_id"] for m in seen] == list(range(20))
    assert all(m["source"] == "video" and m["people"] == [] for m in seen)


def test_benchmark_scene(video):
    measured = benchmark_scene(video, rate=10)
    assert measured["frames"] == 20 and measured["people_found"] == 0
    assert measured["detector"] == scene.DEFAULT_DETECTOR
    assert 0 < measured["median_ms"] <= measured["slowest_5_percent_ms"]
    assert math.isfinite(measured["possible_frames_per_second"])


def test_a_camera_that_comes_and_goes():
    attempts = iter([0, 2, 0, 1])  # images each time the camera is opened; 0 if it can't be

    def open_images():
        count = next(attempts)
        if count == 0:
            raise OSError("Could not open camera 0")
        for _ in range(count):
            yield 0, np.zeros((48, 64, 3), np.uint8)

    watch = watch_camera(Scene(Fixed(), "camera_0"), open_images, retry_seconds=0)
    said = [(m["type"], m.get("camera_status")) for m in itertools.islice(watch, 7)]
    assert said == [
        ("status", "disconnected"),
        ("status", "active"),
        ("observation", None),
        ("observation", None),
        ("status", "disconnected"),  # stopped, then couldn't be opened: said once
        ("status", "active"),
        ("observation", None),
    ]


def test_a_camera_is_released(monkeypatch):
    released = []

    class Capture:
        def __init__(self, index):
            self.frames = 3

        def set(self, *_):
            pass

        def isOpened(self):
            return True

        def grab(self):
            self.frames -= 1
            return self.frames >= 0

        def retrieve(self):
            return True, np.zeros((4, 4, 3), np.uint8)

        def release(self):
            released.append(True)

    monkeypatch.setattr(device.cv2, "VideoCapture", Capture)
    images = camera_images(0, rate=1000)
    next(images)
    images.close()  # stopped early, as when someone stops watching
    assert released == [True]
    with pytest.raises(OSError, match="stopped"):
        list(camera_images(0, rate=1000))
    assert released == [True, True]


def _logit(p):
    return math.log(p / (1 - p))


def test_query_detectors_give_boxes_in_the_frame_and_weak_people_apart():
    logits = np.full((4, len(scene.LABELS)), _logit(0.01))
    logits[0, 0] = _logit(0.9)  # a person, centred, half the picture wide
    logits[1, 0] = _logit(0.3)  # a weak person
    logits[2, scene.LABELS.index("chair")] = _logit(0.3)  # a chair too weak to report
    logits[3, scene.LABELS.index("cat")] = logits[3, scene.LABELS.index("dog")] = _logit(0.8)
    boxes = np.array(
        [[0.5, 0.5, 0.5, 0.8], [0.1, 0.5, 0.1, 0.4], [0.8, 0.8, 0.2, 0.2], [0.8, 0.2, 0.1, 0.1]]
    )
    found = decode_queries(logits, boxes, (640, 480), 0.5)
    assert [(d.label, d.bbox) for d in found] == [
        ("person", (160, 48, 480, 432)),
        ("cat", (480, 72, 544, 120)),  # one query can name two classes
        ("dog", (480, 72, 544, 120)),
    ]
    assert found[0].confidence == pytest.approx(0.9)
    with_weak = decode_queries(logits, boxes, (640, 480), 0.5, weak_people=0.25)
    assert sorted(d.label for d in with_weak) == ["cat", "dog", "person", "person"]
    assert min(d.confidence for d in with_weak) == pytest.approx(0.3)


def test_each_detector_scores_on_its_own_scale():
    yolox = SceneDetector("yolox_tiny")
    assert (yolox.min_confidence, yolox.weak_people) == (scene.MIN_CONFIDENCE, scene.WEAK_PERSON)
    dfine = SceneDetector("dfine_n")
    assert (dfine.min_confidence, dfine.weak_people) == scene.OPERATING["dfine_n"]
    stricter = SceneDetector("dfine_n", min_confidence=0.7)
    assert (stricter.min_confidence, stricter.weak_people) == (0.7, scene.OPERATING["dfine_n"][1])


def test_the_real_query_detector_finds_nothing_in_an_empty_frame():
    dfine = SceneDetector("dfine_n", 512)
    for shape in ((480, 640, 3), (720, 405, 3)):
        assert dfine.detect(np.full(shape, 128, np.uint8), dfine.weak_people) == []
