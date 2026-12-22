"""Score posture models on labelled household recordings, as monitoring would show them.

Each recording is played through the detector, a Room and the model, exactly as a live camera is,
and what is on screen in every labelled frame is compared with its label. A person who isn't
shown, or whose posture is "unknown", counts as missed: these are end-to-end numbers, lower than
the ones a classifier gets on poses that were already read.

Where several people are in view, a label only counts if it can be tied to one of them, by the
box drawn with it. Other frames are left out, and reported as such.
"""

from collections.abc import Callable
from pathlib import Path

from .device import video_images
from .pose import PoseEstimator
from .posture import UNKNOWN
from .posture_model import PostureModel
from .posture_train import score_predictions
from .room import Room
from .scene import Scene, SceneDetector

RATE = 5.0  # frames a second
POSTURES = ("standing", "sitting", "walking", "lying", "bending")


def spans_at(spans: list[dict], second: float) -> list[dict]:
    return [s for s in spans if s["start_s"] <= second < s["end_s"] and not s["uncertain"]]


def choose(boxes: list[tuple], span: dict, size: tuple[int, int]) -> int | None:
    """Which of these boxes (in pixels) the label is about, or None if that can't be told."""
    if not span.get("bbox"):
        return 0 if len(boxes) == 1 else None
    width, height = size
    drawn = [v * s for v, s in zip(span["bbox"], (width, height, width, height), strict=True)]
    overlaps = [_overlap(box, drawn) for box in boxes]
    best = max(range(len(boxes)), key=overlaps.__getitem__, default=None)
    return best if best is not None and overlaps[best] > 0.1 else None


def _overlap(a: tuple, b: tuple) -> float:
    """Intersection over union."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / area


class _Tally:
    """What one model showed in the labelled frames."""

    def __init__(self):
        self.truth: list[str] = []
        self.said: list[str | None] = []
        self.scenarios: list[str] = []
        self.present = self.present_shown = self.absent = self.absent_shown = 0

    def add(self, spans: list[dict], shown: list[dict], size: tuple, scenario: str) -> bool:
        """False if a posture was labelled but not whose it is."""
        labels = {s["label"] for s in spans}
        if labels & {*POSTURES, "person_present"}:
            self.present += 1
            self.present_shown += bool(shown)
        elif "person_absent" in labels:
            self.absent += 1
            self.absent_shown += bool(shown)
        postures = [s for s in spans if s["label"] in POSTURES]
        clear = True
        for span in postures:
            if not shown:
                state = None
            elif len(postures) > 1 and not span.get("bbox"):
                clear = False
                continue
            else:
                index = choose([t["bbox"] for t in shown], span, size)
                if index is None:
                    clear = False
                    continue
                state = shown[index]["posture"]["state"]
            self.truth.append(span["label"])
            self.said.append(None if state == UNKNOWN else state)
            self.scenarios.append(scenario)
        return clear

    def report(self) -> dict:
        def share(part: int, whole: int) -> float | None:
            return round(part / whole, 4) if whole else None

        by_scenario = {}
        for name in sorted(set(self.scenarios)):
            rows = [i for i, s in enumerate(self.scenarios) if s == name]
            by_scenario[name] = score_predictions(
                [self.truth[i] for i in rows], [self.said[i] for i in rows]
            )
        return {
            "posture": score_predictions(self.truth, self.said) if self.truth else None,
            "by_scenario": by_scenario,
            "presence_recall": share(self.present_shown, self.present),
            "false_presence": share(self.absent_shown, self.absent),
            "present_seconds": round(self.present / RATE, 1),
            "absent_seconds": round(self.absent / RATE, 1),
        }


def evaluate(
    recordings: list[dict],
    models: dict[str, PostureModel],
    detector: SceneDetector,
    on_recording: Callable[[int], None] = lambda done: None,
) -> dict:
    """`recordings` have an `id`, `path`, `scenario` and `spans` (their labels). Returns a report
    per model, by its name in `models`."""
    tallies = {name: _Tally() for name in models}
    unclear = labelled = 0
    readers: dict[str, PoseEstimator] = {}
    try:
        for name in models:
            readers[name] = PoseEstimator(warm=1)
        for done, recording in enumerate(recordings):
            scene = Scene(detector, recording["id"], source="video")
            rooms = {
                name: Room(f"{recording['id']}-{name}", readers[name], None, model=model)
                for name, model in models.items()
            }
            for time_ms, image in video_images(Path(recording["path"]), rate=RATE):
                seen = scene.observe(image, time_ms)
                spans = spans_at(recording["spans"], time_ms / 1000)
                labelled += bool(spans)
                clear = True
                for name, room in rooms.items():
                    tracks = room.observe(seen, image).view["tracks"]
                    if spans:
                        shown = [t for t in tracks if t["observed"]]
                        size = (image.shape[1], image.shape[0])
                        clear &= tallies[name].add(spans, shown, size, recording["scenario"])
                unclear += not clear
            for room in rooms.values():
                room.close()
            on_recording(done + 1)
    finally:
        for reader in readers.values():
            reader.close()
    return {
        "labelled_seconds": round(labelled / RATE, 1),
        "unclear_seconds": round(unclear / RATE, 1),  # several people, and no box to tell whose
        "models": {name: tally.report() for name, tally in tallies.items()},
    }
