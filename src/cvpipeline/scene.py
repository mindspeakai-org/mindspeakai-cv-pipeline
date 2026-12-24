"""Find people, household objects and pets in an image, with one pass of one detector.

The detector is D-FINE-N (Apache 2.0) at 512 pixels, pretrained on the 80 COCO classes and run
with OpenCV. It replaced YOLOX-Tiny in Phase 9A.1: at about the same cost it found more of the
people really there and invented almost none (PHASE_9A_1.md). YOLOX models remain available.
Every category comes from the same pass, so adding one costs nothing at run time.

Conventions shared by everything that reads an Observation:

- A box is `[x_min, y_min, x_max, y_max]` in whole pixels of the frame that was analysed, which
  is `frame_width` by `frame_height`. The origin is the top-left corner, x grows to the right and
  y downwards. Boxes are clipped to the frame and are never empty.
- `confidence` is the detector's score from 0 to 1: how likely it is that the box holds that
  class. Anything below the detector's `min_confidence` is left out. Weaker person boxes, down to
  its `weak_people`, are kept apart in `weak_people` for a tracker, which uses them only to
  continue people it already follows. They are never sent or counted. Detectors score
  differently, so each has its own pair (OPERATING), chosen on development footage. Weaker boxes
  of the things in TRACKED, down to WEAK_OBJECT, are kept the same way in `weak_objects`: a
  bottle half covered by a hand scores far lower than the same bottle on a table.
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

from .kinds import TRACKED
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
_TRACKED_IDS = np.array([LABELS.index(label) for label in TRACKED])

# Model name -> the input size it was trained at, in pixels. All share one output format.
DETECTORS = {
    "yolox_nano": 416,
    "yolox_tiny": 416,
    "yolox_s": 640,
    "yolox_m": 640,
    "dfine_n": 512,
    "dfine_s": 640,
    "rtdetr_v2_r18": 640,
}
# Detectors that answer as DETR does, with a set of queries instead of a grid (see decode_queries)
QUERY_DETECTORS = frozenset({"dfine_n", "dfine_s", "rtdetr_v2_r18"})
DEFAULT_DETECTOR = "dfine_n"
MIN_CONFIDENCE = 0.35
WEAK_PERSON = 0.1  # person boxes from here up to MIN_CONFIDENCE may continue a track
# Per detector, where its scores differ from YOLOX's: (min_confidence, weak_people). D-FINE-N's
# were chosen on development footage (PHASE_9A_1.md): 0.55 counted people best end to end,
# and 0.25 keeps about as many weak boxes as YOLOX-Tiny keeps at 0.1. D-FINE-S needed 0.1 more than
# D-FINE-N to be as precise there, so it has 0.1 more here; that was not tried end to end.
# Detectors not listed were only benchmarked, which sweeps its own thresholds.
OPERATING = {"dfine_n": (0.55, 0.25), "dfine_s": (0.65, 0.35)}
WEAK_OBJECT = 0.2  # boxes of TRACKED things from here up may continue one already followed
SCHEDULES = ("always", "every_2", "every_3", "motion", "uncertainty", "adaptive")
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
    weak_objects: list[Detection] = field(default_factory=list)  # and boxes of TRACKED things
    # Whether the detector ran on this frame (False when scheduled skip carried tracking forward).
    detector_ran: bool = True
    detector_reason: str = "always"
    detector_age_ms: int = 0

    def to_dict(self) -> dict:
        found = asdict(self)
        found.pop("weak_people")
        found.pop("weak_objects")
        metrics = {
            name: found.pop(name)
            for name in (
                "inference_ms",
                "processing_fps",
                "detector_ran",
                "detector_reason",
                "detector_age_ms",
            )
        }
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
        min_confidence: float | None = None,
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
        least, weak = OPERATING.get(model, (MIN_CONFIDENCE, WEAK_PERSON))
        self.min_confidence = least if min_confidence is None else min_confidence
        self.weak_people = min(weak, self.min_confidence)
        self.weak_objects = min(WEAK_OBJECT, self.min_confidence)
        self._cells, self._strides = _grid(size)
        # Reusable buffers avoid allocating new resize/letterbox arrays every frame.
        self._square = np.full((size, size, 3), _PAD, dtype=np.uint8)
        self._stretched = np.empty((size, size, 3), dtype=np.uint8)

    def warm_up(self, frames: int = 1) -> None:
        """Run dummy forward passes once at startup so first real frame has steady latency."""
        blank = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        for _ in range(max(0, frames)):
            self.detect(blank)

    def detect(
        self,
        bgr: np.ndarray,
        weak_people: float | None = None,
        weak_objects: float | None = None,
    ) -> list[Detection]:
        """Everything found in a BGR image, strongest first.

        With `weak_people`, person boxes down to that score are included as well, and with
        `weak_objects` boxes of the things in TRACKED. Everything at `min_confidence` or more is
        exactly what it would be without them.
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
        if self.model in QUERY_DETECTORS:
            self._net.setInput(_stretch(bgr, self.input_size, self._stretched))
            logits, boxes = self._net.forward(["logits", "pred_boxes"])
            return decode_queries(
                logits[0], boxes[0], (width, height), self.min_confidence, weak_people, weak_objects
            )
        scale = min(self.input_size / height, self.input_size / width)
        self._net.setInput(_letterbox(bgr, self.input_size, scale, self._square))
        output = self._net.forward()
        return decode(
            output.reshape(-1, 5 + len(LABELS)),
            self._cells,
            self._strides,
            scale,
            (width, height),
            self.min_confidence,
            weak_people,
            weak_objects,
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


def _letterbox(
    bgr: np.ndarray, size: int, scale: float, out: np.ndarray | None = None
) -> np.ndarray:
    """Shrink to fit, keeping the shape, into the top-left of a grey square. BGR, 0 to 255."""
    height, width = bgr.shape[:2]
    fitted = (max(1, int(width * scale)), max(1, int(height * scale)))
    shrunk = cv2.resize(bgr, fitted, interpolation=cv2.INTER_LINEAR)
    if out is None or out.shape != (size, size, 3):
        square = np.full((size, size, 3), _PAD, dtype=np.uint8)
    else:
        square = out
        square.fill(_PAD)
    square[: shrunk.shape[0], : shrunk.shape[1]] = shrunk
    return cv2.dnn.blobFromImage(square)


def _stretch(bgr: np.ndarray, size: int, out: np.ndarray | None = None) -> np.ndarray:
    """Resized to a square without keeping the shape, as DETR models are trained. RGB, 0 to 1."""
    if out is not None and out.shape == (size, size, 3):
        square = cv2.resize(bgr, (size, size), dst=out, interpolation=cv2.INTER_LINEAR)
    else:
        square = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    return cv2.dnn.blobFromImage(square, 1 / 255, swapRB=True)


def decode_queries(
    logits: np.ndarray,
    boxes: np.ndarray,
    frame: tuple[int, int],
    min_confidence: float,
    weak_people: float | None = None,
    weak_objects: float | None = None,
) -> list[Detection]:
    """Turn a DETR model's queries (class logits, and boxes as centre and size in shares of the
    image) into boxes in the frame. A query may name several classes; each one that is likely
    enough is a detection. Overlapping boxes are then thinned as YOLOX's are."""
    scores = 1 / (1 + np.exp(-logits))
    query, class_ids = np.nonzero(scores >= min_confidence)
    lowest = min_confidence
    if weak_people is not None and weak_people < min_confidence:
        weak = np.flatnonzero((scores[:, 0] >= weak_people) & (scores[:, 0] < min_confidence))
        query = np.concatenate([query, weak])
        class_ids = np.concatenate([class_ids, np.zeros(len(weak), int)])
        lowest = weak_people
    if weak_objects is not None and weak_objects < min_confidence:
        things = scores[:, _TRACKED_IDS]
        weak, columns = np.nonzero((things >= weak_objects) & (things < min_confidence))
        query = np.concatenate([query, weak])
        class_ids = np.concatenate([class_ids, _TRACKED_IDS[columns]])
        lowest = min(lowest, weak_objects)
    if query.size == 0:
        return []
    width, height = frame
    centre, size = boxes[query, :2], boxes[query, 2:]
    corners = np.concatenate([centre - size / 2, centre + size / 2], axis=1)
    corners = corners * [width, height, width, height]
    return _thin(corners, scores[query, class_ids], class_ids, frame, min_confidence, lowest)


def decode(
    output: np.ndarray,
    cells: np.ndarray,
    strides: np.ndarray,
    scale: float,
    frame: tuple[int, int],
    min_confidence: float,
    weak_people: float | None = None,
    weak_objects: float | None = None,
) -> list[Detection]:
    """Turn YOLOX's rows of [x, y, w, h, objectness, 80 class scores] into boxes in the frame.

    Person boxes down to `weak_people` are kept too, if it is given, and boxes of the things in
    TRACKED down to `weak_objects`. Overlapping boxes are thinned strongest first, so a weak box
    never removes a stronger one: those at `min_confidence` or more are the same either way.
    """
    scores = output[:, 4:5] * output[:, 5:]
    class_ids = scores.argmax(axis=1)
    confidence = scores[np.arange(len(scores)), class_ids]
    wanted = confidence >= min_confidence
    lowest = min_confidence
    if weak_people is not None and weak_people < min_confidence:
        wanted |= (class_ids == 0) & (confidence >= weak_people)
        lowest = weak_people
    if weak_objects is not None and weak_objects < min_confidence:
        wanted |= np.isin(class_ids, _TRACKED_IDS) & (confidence >= weak_objects)
        lowest = min(lowest, weak_objects)
    keep = np.flatnonzero(wanted)
    if keep.size == 0:
        return []

    centre = (output[keep, :2] + cells[keep]) * strides[keep]
    size = np.exp(np.minimum(output[keep, 2:4], 10)) * strides[keep]  # 10 is far past any image
    corners = np.concatenate([centre - size / 2, centre + size / 2], axis=1) / scale
    return _thin(corners, confidence[keep], class_ids[keep], frame, min_confidence, lowest)


def _thin(
    corners: np.ndarray,
    confidence: np.ndarray,
    class_ids: np.ndarray,
    frame: tuple[int, int],
    min_confidence: float,
    lowest: float,
) -> list[Detection]:
    """Boxes clipped to the frame, overlapping ones of a class thinned strongest first."""
    width, height = frame
    corners = np.clip(np.round(corners), 0, [width, height, width, height]).astype(int)
    real = (corners[:, 2] > corners[:, 0]) & (corners[:, 3] > corners[:, 1])
    corners, confidence, class_ids = corners[real], confidence[real], class_ids[real]
    if len(corners) == 0:
        return []

    boxes = np.concatenate([corners[:, :2], corners[:, 2:] - corners[:, :2]], axis=1)
    chosen = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), confidence.tolist(), class_ids.tolist(), lowest, NMS_OVERLAP
    )
    found = [
        Detection(
            int(class_ids[i]),
            LABELS[class_ids[i]],
            tuple(int(v) for v in corners[i]),
            _score(float(confidence[i]), min_confidence),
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


def part_of(box: tuple, other: tuple) -> float:
    """The share of a box that lies inside another."""
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)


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


@dataclass(frozen=True)
class ScheduleDecision:
    run: bool
    reason: str


class DetectorScheduler:
    """Decides whether to run the person detector on the current frame.

    Supports:
    - `always`: every frame (baseline)
    - `every_2` / `every_3`: fixed cadence
    - `motion`: run when frame change, outside-track motion or max staleness triggers it
    - `uncertainty`: run when tracks are uncertain/tentative/lost/crowded/low-confidence
    - `adaptive`: combines cadence, motion, scene change, uncertainty and bounded staleness
    """

    def __init__(
        self,
        mode: str = "always",
        max_skip_frames: int = 2,
        max_skip_ms: int = 450,
        motion_diff: float = 12.0,
        motion_share: float = 0.015,
        scene_change_diff: float = 18.0,
        low_confidence: float = 0.65,
        rapid_speed: float = 0.35,
    ):
        if mode not in SCHEDULES:
            raise ValueError(f"Unknown schedule mode '{mode}'. Choose from {', '.join(SCHEDULES)}")
        self.mode = mode
        self.max_skip_frames = max(0, max_skip_frames)
        self.max_skip_ms = max(0, max_skip_ms)
        self.motion_diff = motion_diff
        self.motion_share = motion_share
        self.scene_change_diff = scene_change_diff
        self.low_confidence = low_confidence
        self.rapid_speed = rapid_speed
        self._last_gray: np.ndarray | None = None
        self._last_detect_ms: int | None = None
        self._skipped = 0
        self.runs = 0
        self.skips = 0

    def decide(
        self,
        bgr: np.ndarray,
        timestamp_ms: int,
        hints: dict | None = None,
    ) -> ScheduleDecision:
        hints = hints or {}
        if self.mode == "always":
            return self._mark_run(bgr, timestamp_ms, "always")
        if self._last_detect_ms is None:
            return self._mark_run(bgr, timestamp_ms, "initial")
        if timestamp_ms < self._last_detect_ms:
            return self._mark_run(bgr, timestamp_ms, "clock_reset")

        age_ms = timestamp_ms - self._last_detect_ms
        if age_ms >= self.max_skip_ms:
            return self._mark_run(bgr, timestamp_ms, "max_age")

        if self.mode == "every_2":
            if self._skipped >= 1:
                return self._mark_run(bgr, timestamp_ms, "cadence_2")
            return self._mark_skip("skip_cadence")

        if self.mode == "every_3":
            if self._skipped >= 2:
                return self._mark_run(bgr, timestamp_ms, "cadence_3")
            return self._mark_skip("skip_cadence")

        if self._skipped >= self.max_skip_frames:
            return self._mark_run(bgr, timestamp_ms, "max_skip")

        # Uncertainty triggers
        if self.mode in ("uncertainty", "adaptive"):
            if hints.get("tentative", 0) > 0:
                return self._mark_run(bgr, timestamp_ms, "tentative_track")
            if hints.get("lost", 0) > 0:
                return self._mark_run(bgr, timestamp_ms, "lost_track")
            if hints.get("crowded", False):
                return self._mark_run(bgr, timestamp_ms, "crowded")
            if hints.get("unverified", 0) > 0:
                return self._mark_run(bgr, timestamp_ms, "unverified_candidate")
            min_conf = hints.get("min_confidence")
            if min_conf is not None and min_conf < self.low_confidence:
                return self._mark_run(bgr, timestamp_ms, "low_confidence")
            max_speed = hints.get("max_speed")
            if max_speed is not None and max_speed >= self.rapid_speed:
                return self._mark_run(bgr, timestamp_ms, "rapid_motion")
            if hints.get("camera_moved", False):
                return self._mark_run(bgr, timestamp_ms, "camera_movement")

        # Motion / scene-change triggers on a tiny grey thumbnail (0.2 ms)
        if self.mode in ("motion", "adaptive"):
            small = _motion_thumb(bgr)
            if self._last_gray is None or self._last_gray.shape != small.shape:
                self._last_gray = small
                return self._mark_run(bgr, timestamp_ms, "initial_thumb")
            diff = cv2.absdiff(small, self._last_gray)
            mean_diff = float(diff.mean())
            if mean_diff >= self.scene_change_diff:
                self._last_gray = small
                return self._mark_run(bgr, timestamp_ms, "scene_change")
            # Check motion specifically outside known tracked boxes (new arrival!)
            boxes = hints.get("tracked_boxes") or ()
            outside_share = _outside_motion(diff, boxes, bgr.shape[:2], self.motion_diff)
            if outside_share >= self.motion_share:
                self._last_gray = small
                return self._mark_run(bgr, timestamp_ms, "arrival_motion")
            if self.mode == "motion" and mean_diff >= self.motion_diff * 0.6:
                self._last_gray = small
                return self._mark_run(bgr, timestamp_ms, "motion")
            # Keep the reference fresh only when we actually run the detector.
            return self._mark_skip("stable_skip")

        # Uncertainty mode with stable tracks can safely skip until max_skip_frames.
        return self._mark_skip("confident_skip")

    def _mark_run(self, bgr: np.ndarray, timestamp_ms: int, reason: str) -> ScheduleDecision:
        if self.mode in ("motion", "adaptive"):
            self._last_gray = _motion_thumb(bgr)
        self._last_detect_ms = timestamp_ms
        self._skipped = 0
        self.runs += 1
        return ScheduleDecision(True, reason)

    def _mark_skip(self, reason: str) -> ScheduleDecision:
        self._skipped += 1
        self.skips += 1
        return ScheduleDecision(False, reason)


def _motion_thumb(bgr: np.ndarray, width: int = 96) -> np.ndarray:
    height, orig_w = bgr.shape[:2]
    size = (width, max(8, round(height * (width / max(orig_w, 1)))))
    return cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _outside_motion(
    diff: np.ndarray,
    boxes: list | tuple,
    frame_shape: tuple[int, int],
    threshold: float,
) -> float:
    th, tw = diff.shape[:2]
    fh, fw = frame_shape
    if fh <= 0 or fw <= 0:
        return 0.0
    mask = np.ones((th, tw), dtype=bool)
    sx, sy = tw / fw, th / fh
    for x1, y1, x2, y2 in boxes:
        lx1, ly1 = max(0, int(x1 * sx) - 2), max(0, int(y1 * sy) - 2)
        lx2, ly2 = min(tw, int(x2 * sx) + 2), min(th, int(y2 * sy) + 2)
        mask[ly1:ly2, lx1:lx2] = False
    area = int(mask.sum())
    if area <= 0:
        return 0.0
    return float((diff[mask] >= threshold).sum()) / area


class Scene:
    """One camera or video: numbers its frames and measures how fast they are analysed."""

    def __init__(
        self,
        detector: SceneDetector,
        camera_id: str,
        source: str = "camera",
        scheduler: DetectorScheduler | None = None,
    ):
        self.detector = detector
        self.camera_id = camera_id
        self.source = source
        self.scheduler = scheduler or DetectorScheduler("always")
        self.frames = 0
        self._rate = FrameRate()
        self._last_objects: list[Detection] = []
        self._last_pets: list[Detection] = []
        self._last_detector_ms: int | None = None

    def observe(self, bgr: np.ndarray, timestamp_ms: int, hints: dict | None = None) -> Observation:
        decision = self.scheduler.decide(bgr, timestamp_ms, hints)
        height, width = bgr.shape[:2]
        if decision.run:
            start = time.perf_counter()
            found = self.detector.detect(bgr, self.detector.weak_people, self.detector.weak_objects)
            took = (time.perf_counter() - start) * 1000
            least = self.detector.min_confidence
            people, objects, pets = split([d for d in found if d.confidence >= least])
            weak = weak_candidates(found, least, objects)
            faint = [d for d in found if d.confidence < least and d.label in TRACKED]
            self._last_objects, self._last_pets = objects, pets
            self._last_detector_ms = timestamp_ms
            age_ms = 0
        else:
            took = 0.0
            people, objects, pets, weak = [], list(self._last_objects), list(self._last_pets), []
            faint = []
            age_ms = max(0, timestamp_ms - (self._last_detector_ms or timestamp_ms))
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
            weak_people=weak,
            weak_objects=faint,
            detector_ran=decision.run,
            detector_reason=decision.reason,
            detector_age_ms=age_ms,
        )
        self.frames += 1
        return observation
