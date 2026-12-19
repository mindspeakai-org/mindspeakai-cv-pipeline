"""Find people, household objects and pets in an image, with one pass of one detector.

The detector is YOLOX (Apache 2.0), pretrained on the 80 COCO classes and run with OpenCV. Every
category comes from the same pass, so adding one costs nothing at run time.

Conventions shared by everything that reads an Observation:

- A box is `[x_min, y_min, x_max, y_max]` in whole pixels of the frame that was analysed, which
  is `frame_width` by `frame_height`. The origin is the top-left corner, x grows to the right and
  y downwards. Boxes are clipped to the frame and are never empty.
- `confidence` is the detector's score from 0 to 1: how likely it is that the box holds that
  class. Anything below the detector's `min_confidence` is left out. Weaker person boxes, down to
  WEAK_PERSON, are kept apart in `weak_people` for a tracker, which uses them only to continue
  people it already follows. They are never sent or counted.
- `timestamp_ms` is when the frame was captured. From a camera that is milliseconds since the
  Unix epoch, by the capturing device's clock. From a recorded video it is the frame's position
  in the video, so results line up with the footage.
- Empty lists mean the frame was analysed and nothing was found: an empty room. A paused or
  disconnected camera produces no observations at all, never empty ones. Instead a status
  message (see `camera_status`) says when it stopped and started again.
- Nothing here keeps identities: a box in one frame is unrelated to any box in the next. The
  `tracking` module follows people from frame to frame.
"""

import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .models import ensure_model

# COCO's classes in the detector's order: the class id is the position in this list.
LABELS = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)  # fmt: skip
PERSON = "person"
PETS = frozenset({"cat", "dog"})
# COCO's furniture, electronic, appliance, kitchen, food, accessory and indoor groups. Vehicles,
# street furniture, sports gear and wild animals are dropped: indoors they are only mistakes.
HOUSEHOLD = frozenset(LABELS[24:29] + LABELS[39:56] + LABELS[56:80])

# Model name -> the input size it was trained at, in pixels. All share one output format.
DETECTORS = {"yolox_nano": 416, "yolox_tiny": 416, "yolox_s": 640}
DEFAULT_DETECTOR = "yolox_tiny"
MIN_CONFIDENCE = 0.35
WEAK_PERSON = 0.1  # person boxes from here up to MIN_CONFIDENCE may continue a track
NMS_OVERLAP = 0.45  # boxes of one class overlapping more than this are the same thing
SAME_ANIMAL = 0.85  # a cat and a dog overlapping this much are one animal, called both
ON_SCREEN = 0.8  # share of a person's box inside a TV's that puts them on its screen
_STRIDES = (8, 16, 32)
_PAD = 114  # the grey YOLOX was trained to see around a letterboxed image


class DetectorError(Exception):
    """The detector could not be loaded."""


@dataclass(frozen=True)
class Detection:
    class_id: int  # position in LABELS
    label: str
    bbox: tuple[int, int, int, int]  # x_min, y_min, x_max, y_max: see the module's docstring
    confidence: float


@dataclass(frozen=True)
class Observation:
    """What one analysed frame showed. Its dictionary form is what the API sends."""

    camera_id: str
    frame_id: int  # counts the frames analysed in one session or video, from 0
    timestamp_ms: int
    source: str  # "camera" or "video"
    frame_width: int
    frame_height: int
    people: list[Detection]
    objects: list[Detection]
    pets: list[Detection]
    inference_ms: float  # finding everything in this frame, from image to boxes
    processing_fps: float | None  # frames analysed a second, lately; None until there are two
    # Person boxes too weak to report, for a tracker only. Not part of the dictionary form.
    weak_people: list[Detection] = field(default_factory=list)

    def to_dict(self) -> dict:
        found = asdict(self)
        found.pop("weak_people")
        metrics = {name: found.pop(name) for name in ("inference_ms", "processing_fps")}
        for group in ("people", "objects", "pets"):
            for detection in found[group]:
                detection["bbox"] = list(detection["bbox"])
        return {"type": "observation", **found, "metrics": metrics}


# What a camera is doing. Only an active camera produces observations.
CAMERA_STATUSES = ("active", "paused", "disconnected")


def camera_status(camera_id: str, status: str, timestamp_ms: int) -> dict:
    """Says that a camera changed state, so that a gap in observations has a known cause."""
    if status not in CAMERA_STATUSES:
        raise ValueError(f"Unknown camera status {status}")
    return {
        "type": "status",
        "camera_id": camera_id,
        "camera_status": status,
        "timestamp_ms": timestamp_ms,
    }


class SceneDetector:
    """Loads the model once, then finds everything in one image per call.

    Not safe to call from two threads at once: share one behind a lock.
    """

    def __init__(
        self,
        model: str = DEFAULT_DETECTOR,
        input_size: int | None = None,
        min_confidence: float = MIN_CONFIDENCE,
    ):
        if model not in DETECTORS:
            raise ValueError(f"Unknown detector {model}. Choose from {', '.join(DETECTORS)}")
        size = input_size or DETECTORS[model]
        if size <= 0 or size % _STRIDES[-1]:
            raise ValueError(f"The input size must be a multiple of {_STRIDES[-1]}")
        try:
            self._net = cv2.dnn.readNetFromONNX(str(ensure_model(model)))
        except (OSError, RuntimeError, cv2.error) as error:
            raise DetectorError(f"Could not load the {model} detector: {error}") from error
        self.model = model
        self.input_size = size
        self.min_confidence = min_confidence
        self._cells, self._strides = _grid(size)

    def detect(self, bgr: np.ndarray, weak_people: float | None = None) -> list[Detection]:
        """Everything found in a BGR image, strongest first.

        With `weak_people`, person boxes down to that score are included as well. Everything at
        `min_confidence` or more is exactly what it would be without them.
        """
        if not (
            isinstance(bgr, np.ndarray)
            and bgr.dtype == np.uint8
            and bgr.ndim == 3
            and bgr.shape[2] == 3
            and min(bgr.shape[:2]) > 0
        ):
            raise ValueError("Expected a BGR image of shape (height, width, 3) and type uint8")
        height, width = bgr.shape[:2]
        scale = min(self.input_size / height, self.input_size / width)
        self._net.setInput(_letterbox(bgr, self.input_size, scale))
        output = self._net.forward()
        return decode(
            output.reshape(-1, 5 + len(LABELS)),
            self._cells,
            self._strides,
            scale,
            (width, height),
            self.min_confidence,
            weak_people,
        )


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Each output row's cell and stride, in the order YOLOX writes them."""
    cells, strides = [], []
    for stride in _STRIDES:
        count = size // stride
        ys, xs = np.mgrid[0:count, 0:count]
        cells.append(np.stack([xs.ravel(), ys.ravel()], axis=1))
        strides.append(np.full((count * count, 1), stride))
    return np.concatenate(cells).astype(np.float32), np.concatenate(strides).astype(np.float32)


def _letterbox(bgr: np.ndarray, size: int, scale: float) -> np.ndarray:
    """Shrink to fit, keeping the shape, into the top-left of a grey square. BGR, 0 to 255."""
    height, width = bgr.shape[:2]
    fitted = (max(1, int(width * scale)), max(1, int(height * scale)))
    shrunk = cv2.resize(bgr, fitted, interpolation=cv2.INTER_LINEAR)
    square = np.full((size, size, 3), _PAD, dtype=np.uint8)
    square[: shrunk.shape[0], : shrunk.shape[1]] = shrunk
    return cv2.dnn.blobFromImage(square)


def decode(
    output: np.ndarray,
    cells: np.ndarray,
    strides: np.ndarray,
    scale: float,
    frame: tuple[int, int],
    min_confidence: float,
    weak_people: float | None = None,
) -> list[Detection]:
    """Turn YOLOX's rows of [x, y, w, h, objectness, 80 class scores] into boxes in the frame.

    Person boxes down to `weak_people` are kept too, if it is given. Overlapping boxes are thinned
    strongest first, so a weak box never removes a stronger one: the boxes at `min_confidence` or
    more are the same either way.
    """
    scores = output[:, 4:5] * output[:, 5:]
    class_ids = scores.argmax(axis=1)
    confidence = scores[np.arange(len(scores)), class_ids]
    wanted = confidence >= min_confidence
    lowest = min_confidence
    if weak_people is not None and weak_people < min_confidence:
        wanted |= (class_ids == 0) & (confidence >= weak_people)
        lowest = weak_people
    keep = np.flatnonzero(wanted)
    if keep.size == 0:
        return []

    centre = (output[keep, :2] + cells[keep]) * strides[keep]
    size = np.exp(np.minimum(output[keep, 2:4], 10)) * strides[keep]  # 10 is far past any image
    corners = np.concatenate([centre - size / 2, centre + size / 2], axis=1) / scale
    width, height = frame
    corners = np.clip(np.round(corners), 0, [width, height, width, height]).astype(int)
    real = (corners[:, 2] > corners[:, 0]) & (corners[:, 3] > corners[:, 1])
    corners, keep = corners[real], keep[real]
    if keep.size == 0:
        return []

    boxes = np.concatenate([corners[:, :2], corners[:, 2:] - corners[:, :2]], axis=1)
    chosen = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(),
        confidence[keep].tolist(),
        class_ids[keep].tolist(),
        lowest,
        NMS_OVERLAP,
    )
    found = [
        Detection(
            int(class_ids[keep[i]]),
            LABELS[class_ids[keep[i]]],
            tuple(int(v) for v in corners[i]),
            _score(float(confidence[keep[i]]), min_confidence),
        )
        for i in np.asarray(chosen, dtype=int).ravel()
    ]
    return sorted(found, key=lambda detection: -detection.confidence)


def split(found: list[Detection]) -> tuple[list[Detection], list[Detection], list[Detection]]:
    """People, household objects and pets. Classes that don't belong in a home are dropped.

    People on a TV's screen aren't in the room, so they are dropped too. Pets aren't: cats sit in
    boxes and cat houses that look like screens. An animal found as both a cat and a dog is kept as
    whichever is more likely.
    """
    objects = [d for d in found if d.label in HOUSEHOLD]
    screens = [d.bbox for d in objects if d.label == "tv"]
    people = [
        d for d in found if d.label == PERSON and not any(_on_screen(d.bbox, tv) for tv in screens)
    ]
    pets: list[Detection] = []
    for pet in sorted((d for d in found if d.label in PETS), key=lambda d: -d.confidence):
        if all(overlap(pet.bbox, kept.bbox) < SAME_ANIMAL for kept in pets):
            pets.append(pet)
    return people, objects, pets


def _score(confidence: float, min_confidence: float) -> float:
    """Rounded for sending; a weak box is rounded down, so it can't round up into the reported."""
    if confidence < min_confidence:
        return math.floor(confidence * 1000) / 1000
    return round(confidence, 3)


def weak_candidates(
    found: list[Detection], min_confidence: float, objects: list[Detection]
) -> list[Detection]:
    """Person boxes under `min_confidence`, leaving out anyone on a TV's screen, as split does."""
    screens = [d.bbox for d in objects if d.label == "tv"]
    return [
        d
        for d in found
        if d.label == PERSON
        and d.confidence < min_confidence
        and not any(_on_screen(d.bbox, tv) for tv in screens)
    ]


def _on_screen(box: tuple[int, int, int, int], tv: tuple[int, int, int, int]) -> bool:
    """Mostly inside the TV, and smaller than it: someone standing in front fills more of it."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area > 0.95 * (tv[2] - tv[0]) * (tv[3] - tv[1]):
        return False
    return _inside(box, tv) / area >= ON_SCREEN


def _inside(box: tuple[int, int, int, int], other: tuple[int, int, int, int]) -> int:
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    return max(width, 0) * max(height, 0)


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two [x_min, y_min, x_max, y_max] boxes."""
    shared = _inside(a, b)
    if not shared:
        return 0.0
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


class FrameRate:
    """How many frames a second were analysed over the last few seconds."""

    def __init__(self, seconds: float = 3.0):
        self.seconds = seconds
        self._times: deque[float] = deque()

    def tick(self, now: float | None = None) -> float | None:
        now = time.monotonic() if now is None else now
        self._times.append(now)
        while now - self._times[0] > self.seconds:
            self._times.popleft()
        if len(self._times) < 2 or now == self._times[0]:
            return None
        return round((len(self._times) - 1) / (now - self._times[0]), 1)


class Scene:
    """One camera or video: numbers its frames and measures how fast they are analysed."""

    def __init__(self, detector: SceneDetector, camera_id: str, source: str = "camera"):
        self.detector = detector
        self.camera_id = camera_id
        self.source = source
        self.frames = 0
        self._rate = FrameRate()

    def observe(self, bgr: np.ndarray, timestamp_ms: int) -> Observation:
        start = time.perf_counter()
        found = self.detector.detect(bgr, WEAK_PERSON)
        took = (time.perf_counter() - start) * 1000
        least = self.detector.min_confidence
        people, objects, pets = split([d for d in found if d.confidence >= least])
        height, width = bgr.shape[:2]
        observation = Observation(
            camera_id=self.camera_id,
            frame_id=self.frames,
            timestamp_ms=timestamp_ms,
            source=self.source,
            frame_width=width,
            frame_height=height,
            people=people,
            objects=objects,
            pets=pets,
            inference_ms=round(took, 1),
            processing_fps=self._rate.tick(),
            weak_people=weak_candidates(found, least, objects),
        )
        self.frames += 1
        return observation
