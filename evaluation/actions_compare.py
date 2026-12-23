"""Phase 9D against Phase 9C: what each way of recognising adds, on the same frames.

  uv run python evaluation/actions_compare.py clips DATASET FOLDS OUT.json [--part 0 --of 6]
  uv run python evaluation/actions_compare.py table OUT.json...
  uv run python evaluation/actions_compare.py videos VIDEO...
  uv run python evaluation/actions_compare.py speed VIDEO... [--seconds 10] [--ways A]

`clips` runs the whole program, as the Monitor page does, over the 64 clips of HMDB51 that Phase
9C was measured on (32 of drinking, 8 each of eating, smoking, talking and brushing hair: `CHOSEN`),
once for each of `WAYS`, A to E unless told otherwise. FOLDS is what `action_learning.py learn
--folds` wrote: every clip is seen by models that were never taught with its film. `table` adds the
parts up. Whether anything it lists as "also told" is true isn't labelled: look at the clip. `--all`
takes every development clip of those classes, for fewer of the ways.

`videos` prints what is told of other videos, with the shipped models. Compare it with the video by
eye. `speed` plays videos in their own time, as a camera would, and measures each way in turn: run
it with nothing else running, and note the load it prints. Only the models that the chosen ways use
are loaded, so for the memory one of them needs, run it by itself.

MediaPipe writes a page of its own to stderr for every way: `2>/dev/null` hides it, and any error.

These are development clips, looked at while the rules were made. They say how the ways compare,
not how often any of them will be right in somebody's home.
"""

import argparse
import json
import os
import random
import resource
import time
from collections import Counter
from collections.abc import Iterable
from itertools import takewhile
from pathlib import Path

import cv2
import numpy as np
from actions import frames

from cvpipeline.closer import CloserLook
from cvpipeline.fusion import Paths
from cvpipeline.hands import HandReader
from cvpipeline.interactions import Interactions
from cvpipeline.movement_model import PATH as FOREST
from cvpipeline.movement_model import MovementModel, shipped
from cvpipeline.pose import PoseEstimator
from cvpipeline.room import Action, Room
from cvpipeline.scene import Scene, SceneDetector
from cvpipeline.video_actions import HEAD, Head, VideoModel, VideoReader

HERE = Path(__file__).parent
CHOSEN = (("drink", 32), ("eat", 8), ("smoke", 8), ("talk", 8), ("brush_hair", 8))
WAYS = {
    "A 9C": Paths(closer=False, movement=False, video=False),
    "B movement": Paths(closer=False, video=False),
    "C closer": Paths(movement=False, video=False),
    "D video": Paths(closer=False, movement=False),
    "E all": Paths(),
    "F E but C": Paths(closer=False),  # what the closer look adds to all the others
}
RIGHT = {"drink": "drinking", "eat": "eating", "brush_hair": "combing_hair"}
CLAIMS = ("drinking", "eating", "combing_hair")  # wrong in a clip of anything else
BROAD = ("hand_at_mouth", "hand_to_mouth")  # true of whoever drinks, eats or smokes


def chosen(dataset: Path, everything: bool) -> list[tuple[str, Path]]:
    """The clips, in the order they were drawn for Phase 9C."""
    split = json.loads((HERE / "split.json").read_text())
    allowed, rng, found = set(split["dev"]) - set(split["test"]), random.Random(9), []
    for label, count in CHOSEN:
        clips = []
        for video in sorted((dataset / "videos" / label).glob("*.avi")):
            film = video.stem.rsplit("_", 6)[0].removesuffix(f"_{label}")
            if film in allowed:
                clips.append(video)
        rng.shuffle(clips)
        found += [(label, clip) for clip in (clips if everything else clips[:count])]
    return found


class Remembering:
    """A detector that looks at each frame once, however many ways are tried on it. The frames
    have to be kept until it is told to `forget` them."""

    def __init__(self, detector: SceneDetector):
        self._detector = detector
        self._frames: dict = {}

    def __getattr__(self, name):
        return getattr(self._detector, name)

    def detect(self, image, weak_people=None, weak_objects=None):
        key = (id(image), weak_people, weak_objects)
        if key not in self._frames:
            self._frames[key] = self._detector.detect(image, weak_people, weak_objects)
        return self._frames[key]

    def forget(self):
        self._frames.clear()


class Models:
    """Everything that some ways need, loaded once."""

    def __init__(self, background: bool, ways: Iterable[str] = tuple(WAYS)):
        self.detector = SceneDetector()
        self.pose, self.hands = None, HandReader()
        self.closer = CloserLook(self.detector)
        self.video = VideoModel() if any(WAYS[way].video for way in ways) else None
        self.moves = shipped()
        self.background = background

    def unseen(self, folder: Path) -> None:
        """Use the pair of models in a folder instead of the shipped ones."""
        self.video.head = Head.load(folder / HEAD.name)
        self.moves = MovementModel.load(folder / FOREST.name)

    def room(self, name: str, paths: Paths) -> tuple[Room, VideoReader]:
        # One that has read another clip before reads the next a little differently: enough to
        # tip some scenes, so that what is told would depend on their order
        if self.pose is not None:
            self.pose.close()
        self.pose = PoseEstimator(warm=1)
        reader = VideoReader(lambda: self.video, self.background)
        engine = Interactions(self.hands, paths, self.closer, reader, moves=self.moves)
        return Room(name, self.pose, interactions=engine), reader


def look(models: Models, name: str, shown: Iterable, paths: Paths) -> dict:
    """What is told of one video, and when."""
    scene = Scene(models.detector, name, source="video")
    room, reader = models.room(name, paths)
    actions, told, looks = {}, [], 0
    for ms, image in shown:
        update = room.observe(scene.observe(image, ms), image)
        looks += update.view["metrics"].get("closer_looks", 0)
        for event in update.events:
            told.append(
                {
                    "kind": event.kind,
                    "at": event.at / 1000,
                    "told": ms / 1000,
                    "category": event.detail.get("category"),
                    "quality": event.detail.get("quality"),
                    "action": event.detail.get("action"),
                }
            )
        actions |= {r.id: r for r in update.records if isinstance(r, Action)}
    actions |= {r.id: r for r in room.close().records if isinstance(r, Action)}
    reader.close()
    kept = [
        {
            "id": a.id,
            "kind": a.kind,
            "category": a.category,
            "quality": a.quality,
            "source": a.source,
            "began": a.started_at / 1000,
            "ended": a.ended_at / 1000,
            "hand": a.hand,
            "signs": a.signs,
        }
        for a in sorted(actions.values(), key=lambda a: a.started_at)
    ]
    return {"events": told, "actions": kept, "looks": looks, "pictures": reader.shown}


def clips(dataset: Path, folds: Path, out: Path, part: int, of: int, ways: list, every: bool):
    cv2.setNumThreads(2)
    films = json.loads((folds / "films.json").read_text())
    models, found, started = Models(background=False), [], time.monotonic()
    models.detector = Remembering(models.detector)
    for label, video in chosen(dataset, every)[part::of]:
        models.unseen(folds / str(films[video.stem.rsplit("_", 6)[0].removesuffix(f"_{label}")]))
        shown = list(frames(str(video), 10))
        told = {way: look(models, f"{video.stem} {way}", shown, WAYS[way]) for way in ways}
        found.append({"label": label, "clip": video.stem, "seconds": shown[-1][0] / 1000} | told)
        models.detector.forget()
    out.write_text(json.dumps(found, indent=1) + "\n")
    print(f"part {part}: {len(found)} clips in {time.monotonic() - started:.0f} s", flush=True)


def kinds(told: dict, quality: tuple = ("strong", "fair", "weak")) -> set[str]:
    return {a["kind"] for a in told["actions"] if a["quality"] in quality}


def table(parts: list[Path]) -> None:
    found = [clip for part in parts for clip in json.loads(part.read_text())]
    labels = [label for label, _ in CHOSEN]
    count = Counter(clip["label"] for clip in found)
    for way in [w for w in WAYS if w in found[0]]:
        print(f"\n{way}")
        print(
            f"  {'':11}{'clips':>6}{'right':>7}{'broadly':>9}{'nothing':>9}{'wrong':>7}   wrong as"
        )
        also = {}
        for label in labels:
            right = broad = nothing = wrong = 0
            wrongly, others = Counter(), Counter()
            for clip in (c for c in found if c["label"] == label):
                told = kinds(clip[way])
                mistaken = told & set(CLAIMS) - {RIGHT.get(label)}
                if RIGHT.get(label) in told:
                    right += 1
                elif told & set(BROAD) and label in ("drink", "eat", "smoke"):
                    broad += 1
                elif not told:
                    nothing += 1
                wrong += bool(mistaken)
                wrongly.update(mistaken)
                others.update(
                    {
                        f"{a['kind']} {a['category'] or ''}".strip()
                        for a in clip[way]["actions"]
                        if a["kind"] not in (*CLAIMS, *BROAD)
                    }
                )
            also[label] = others
            print(
                f"  {label:11}{count[label]:>6}{right:>7}{broad:>9}{nothing:>9}{wrong:>7}   "
                + ", ".join(f"{k} {n}" for k, n in wrongly.items())
            )
        quality, source, delays = Counter(), Counter(), []
        for clip in (c for c in found if c["label"] == "drink"):
            drinks = [a for a in clip[way]["actions"] if a["kind"] == "drinking"]
            if drinks:
                best = min(drinks, key=lambda a: ("strong", "fair", "weak").index(a["quality"]))
                quality[best["quality"]] += 1
                source[best["source"]] += 1
                said = [e for e in clip[way]["events"] if e["kind"] == "drinking_started"]
                delays += [min(e["told"] - e["at"] for e in said)] if said else []
        late = f"{np.median(delays):.1f} s after it began" if delays else "-"
        print(f"  drinking told as {dict(quality)}, by {dict(source)}, {late} (median)")
        for label, others in also.items():
            if others:
                listed = ", ".join(f"{k} {n}" for k, n in others.most_common())
                print(f"  also told in {label}: {listed}")


def videos(paths: list[Path], ways: list) -> None:
    models = Models(background=False, ways=ways)
    for video in paths:
        print(f"\n{video}")
        for way in ways:
            told = look(models, f"{video} {way}", frames(str(video), 10), WAYS[way])
            print(f"  {way}: {told['looks']} closer looks, {told['pictures']} pictures")
            for a in told["actions"]:
                what = f"{a['kind']} {a['category'] or ''}".strip()
                span = f"{a['began']:5.1f}-{a['ended']:4.1f} s"
                print(f"    {span}  {what:26} {a['quality']:7} {a['source']}")
            others = [e for e in told["events"] if e["kind"] in ("picked_up", "placed_down")]
            for e in others:
                print(f"    {e['at']:5.1f}        {e['kind']} {e['category']} {e['quality']}")


def speed(paths: list[Path], seconds: float, rounds: int, ways: list) -> None:
    models = Models(background=True, ways=ways)
    for video in paths:
        shown = takewhile(lambda frame: frame[0] <= seconds * 1000, frames(str(video), 30))
        encoded = [(ms, cv2.imencode(".jpg", image, [1, 80])[1]) for ms, image in shown]
        height, width = cv2.imdecode(encoded[0][1], cv2.IMREAD_COLOR).shape[:2]
        print(f"\n{video.name} {width}x{height}, load {os.getloadavg()[0]:.1f}")
        found: dict = {way: [] for way in ways}
        for turn in range(rounds + 1):  # the first warms everything up
            for way in ways if turn % 2 else reversed(ways):
                found[way].append(play(models, encoded, WAYS[way], way))
        for way, runs in found.items():
            took = np.concatenate([run["took"] for run in runs[1:]])
            rate = np.mean([len(run["took"]) / run["seconds"] for run in runs[1:]])
            costs = {
                name: np.mean([c.get(name, 0.0) for run in runs[1:] for c in run["costs"]])
                for name in ("pose_ms", "interaction_ms", "closer_ms", "movement_ms", "video_ms")
            }
            print(
                f"  {way:11}{rate:5.1f} frames/s, median {np.median(took):4.0f} ms,"
                f" p95 {np.percentile(took, 95):4.0f} ms; "
                + ", ".join(f"{k.removesuffix('_ms')} {v:.1f}" for k, v in costs.items())
            )
            if WAYS[way].video:
                shown = sum(run["pictures"] for run in runs[1:])
                a_second = shown / sum(run["seconds"] for run in runs[1:])
                each = [t for run in runs[1:] for c in run["costs"] if (t := c["video_model_ms"])]
                behind = np.concatenate([run["behind"] for run in runs[1:]])
                print(
                    f"{'':13}beside that, {a_second:.1f} pictures/s"
                    + (f" at {np.median(each):.0f} ms each" if each else "")
                    + (f", answers {np.median(behind):.2f} s old" if len(behind) else "")
                    + f", {sum(run['left_out'] for run in runs[1:])} more left out"
                )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"\nmost memory used, with what these ways need: {peak:.0f} MB")


def play(models: Models, encoded: list, paths: Paths, way: str) -> dict:
    """One video in its own time: whatever is too slow sees fewer frames, as with a camera."""
    scene = Scene(models.detector, way, source="video")
    room, reader = models.room(way, paths)
    took, costs, behind, latest, began = [], [], [], None, time.monotonic()
    length = encoded[-1][0]
    while (now := (time.monotonic() - began) * 1000) < length:
        ms, jpeg = max((e for e in encoded if e[0] <= now), key=lambda e: e[0])
        if ms == latest:
            time.sleep(0.002)  # faster than the video: wait for its next frame
            continue
        latest = ms
        started = time.monotonic()
        image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        view = room.observe(scene.observe(image, ms), image, paths=True).view
        took.append((time.monotonic() - started) * 1000)
        costs.append({k: v for k, v in view["metrics"].items() if isinstance(v, float)})
        behind += [t["paths"]["video"]["age"] for t in view["tracks"] if t["paths"]["video"]]
    room.close()
    reader.close()
    return {
        "took": took, "costs": costs, "behind": behind, "seconds": now / 1000,
        "pictures": reader.shown, "left_out": reader.left_out,
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("clips")
    one.add_argument("dataset", type=Path)
    one.add_argument("folds", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--part", type=int, default=0)
    one.add_argument("--of", type=int, default=1)
    one.add_argument("--all", action="store_true")
    commands.add_parser("table").add_argument("parts", nargs="+", type=Path)
    for name in ("videos", "speed"):
        commands.add_parser(name).add_argument("videos", nargs="+", type=Path)
    commands.choices["speed"].add_argument("--seconds", type=float, default=10)
    commands.choices["speed"].add_argument("--rounds", type=int, default=2)
    for name in ("clips", "videos", "speed"):
        commands.choices[name].add_argument("--ways", default="ABCDE", help="letters of WAYS")
    options = parser.parse_args()
    if options.command == "table":
        table(options.parts)
        return
    ways = [way for way in WAYS if way[0] in options.ways]
    if options.command == "clips":
        clips(
            options.dataset, options.folds, options.out, options.part, options.of, ways,
            options.all,
        )  # fmt: skip
    elif options.command == "videos":
        videos(options.videos, ways)
    else:
        speed(options.videos, options.seconds, options.rounds, ways)


if __name__ == "__main__":
    main()
