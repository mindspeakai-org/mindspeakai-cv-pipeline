"""Run recognition on a device with a camera and no server.

  cvdevice run bundle/               print what happens, as one line of JSON per change
  cvdevice benchmark bundle/ a.mp4   measure whether this hardware is fast enough
  cvdevice watch                     print the people, objects and pets in view, needs no training
  cvdevice benchmark-scene a.mp4     measure how fast that runs here

Nothing is sent or saved: images are dropped as soon as they have been looked at.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .bundle import Bundle, BundleError
from .features import RATE
from .mimic import COPYING
from .scene import (
    DEFAULT_DETECTOR,
    DETECTORS,
    DetectorError,
    Scene,
    SceneDetector,
    camera_status,
)
from .session import Moment, Session

MIN_RATE = 8  # frames per second; below this, quick strokes get blurred together
WATCH_RATE = 10  # frames per second to look for people and objects; they move slowly
RETRY_SECONDS = 2.0  # between attempts to reopen a camera that stopped


def camera_images(index: int, rate: float = RATE) -> Iterator[tuple[int, np.ndarray]]:
    """Images from a camera with their time in ms, at no more than `rate` a second."""
    capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # prefer fresh images over a backlog
    if not capture.isOpened():
        raise OSError(f"Could not open camera {index}")
    try:
        start, due = time.monotonic(), 0.0
        while capture.grab():
            now = time.monotonic() - start
            if now < due:
                continue
            due = max(due + 1 / rate, now)
            ok, image = capture.retrieve()
            if ok:
                yield round(now * 1000), image
        raise OSError("The camera stopped")
    finally:
        capture.release()


def video_images(
    path: Path, rate: float = RATE, fps: float | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """The same, from a file and as fast as possible. Times are the frames' place in the video.

    `fps` replaces the frame rate the file declares, for files whose header is wrong.
    """
    capture = cv2.VideoCapture(str(path))
    fps = fps or capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not fps:
        raise OSError(f"Could not open {path}")
    try:
        index, due = 0, 0.0
        while capture.grab():
            now = index / fps
            index += 1
            if now + 1e-6 < due:
                continue
            due += 1 / rate
            ok, image = capture.retrieve()
            if ok:
                yield round(now * 1000), image
    finally:
        capture.release()


def summary(moment: Moment, names: dict[int, str]) -> dict:
    """The parts another program would act on."""
    copying = moment.verdict if moment.verdict and moment.verdict.kind == COPYING else None
    return {
        "present": moment.state.status != "nobody",
        "person": names.get(moment.person) if moment.person is not None else None,
        "stranger": moment.stranger,
        "activity": moment.state.activity,
        "copying": names.get(int(copying.target)) if copying else None,
    }


def run(bundle: Bundle, images: Iterator[tuple[int, np.ndarray]]) -> Iterator[dict]:
    """Yield a summary each time it changes."""
    before = None
    with Session() as session:
        for time_ms, image in images:
            moment = session.see(image, time_ms, bundle.activity, bundle.styles, bundle.gallery)
            now = summary(moment, bundle.names)
            if now != before:
                before = now
                yield {"seconds": round(time_ms / 1000, 2), **now}


def benchmark(bundle: Bundle, path: Path) -> dict:
    """Time every frame of a video. Use one with a person in view, or it looks too fast."""
    took, with_person = [], 0
    with Session() as session:
        for time_ms, image in video_images(path):
            start = time.perf_counter()
            moment = session.see(image, time_ms, bundle.activity, bundle.styles, bundle.gallery)
            took.append((time.perf_counter() - start) * 1000)
            with_person += moment.frame.people > 0
    if len(took) < 2:
        raise OSError("The video is too short to measure")
    steady = np.array(took[1:])  # the first frame includes warming up
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rate = 1000 / steady.mean()
    return {
        "frames": len(took),
        "frames_with_a_person": int(with_person),
        "average_ms": round(float(steady.mean()), 1),
        "slowest_5_percent_ms": round(float(np.percentile(steady, 95)), 1),
        "possible_frames_per_second": round(float(rate), 1),
        "fast_enough": bool(rate >= MIN_RATE),
        "memory_mb": round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024)),
    }


def watch_camera(
    scene: Scene, open_images=camera_images, retry_seconds: float = RETRY_SECONDS
) -> Iterator[dict]:
    """Observations from a camera, and a status message whenever it stops or comes back.

    `open_images` returns a camera's images and raises OSError when it can't be opened or stops.
    It is tried again every `retry_seconds`, so unplugging the camera doesn't end the watch.
    """
    status = None
    while True:
        try:
            for _, image in open_images():
                now = _epoch_ms()
                if status != "active":
                    status = "active"
                    yield camera_status(scene.camera_id, status, now)
                yield scene.observe(image, now).to_dict()
            raise OSError("The camera stopped")
        except OSError:
            if status != "disconnected":
                status = "disconnected"
                yield camera_status(scene.camera_id, status, _epoch_ms())
            time.sleep(retry_seconds)


def watch_video(scene: Scene, images: Iterator[tuple[int, np.ndarray]]) -> Iterator[dict]:
    """Observations of a recorded video, timed by their place in it."""
    for time_ms, image in images:
        yield scene.observe(image, time_ms).to_dict()


def _epoch_ms() -> int:
    return round(time.time() * 1000)


def benchmark_scene(
    path: Path, model: str = DEFAULT_DETECTOR, size: int | None = None, rate: float = WATCH_RATE
) -> dict:
    """Time finding people and objects in a video, as `watch` would, frame by frame."""
    start = time.perf_counter()
    detector = SceneDetector(model, size)
    loading = (time.perf_counter() - start) * 1000
    scene = Scene(detector, path.stem, "video")
    took, people, objects, memory = [], 0, 0, []
    cpu_start, wall_start = _cpu_seconds(), time.perf_counter()
    for time_ms, image in video_images(path, rate):
        observation = scene.observe(image, time_ms)
        took.append(observation.inference_ms)
        people += len(observation.people)
        objects += len(observation.objects)
        memory.append(_memory_mb())
    wall = time.perf_counter() - wall_start
    if len(took) < 2:
        raise OSError("The video is too short to measure")
    steady = np.array(took[1:])  # the first frame includes warming up
    measured = [m for m in memory if m is not None]
    return {
        "detector": detector.model,
        "input_size": detector.input_size,
        "loading_ms": round(loading),
        "frames": len(took),
        "people_found": people,
        "objects_found": objects,
        "average_ms": round(float(steady.mean()), 1),
        "median_ms": round(float(np.median(steady)), 1),
        "slowest_5_percent_ms": round(float(np.percentile(steady, 95)), 1),
        "possible_frames_per_second": round(float(1000 / steady.mean()), 1),
        # Reading and shrinking the video is included here, as a camera would need it too.
        "frames_per_second": round(len(took) / wall, 1),
        "cpu_cores_busy": round((_cpu_seconds() - cpu_start) / wall, 2),
        "memory_mb": {"first": measured[0], "last": measured[-1], "most": max(measured)}
        if measured
        else None,
    }


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _memory_mb() -> int | None:
    """Memory in use now, where the system says so (Linux)."""
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, IndexError, ValueError):
        return None
    return round(pages * resource.getpagesize() / 1024**2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run", help="recognise from a camera")
    running.add_argument("bundle", type=Path)
    source = running.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="camera number, 0 by default")
    source.add_argument("--video", type=Path, help="use a recording instead")
    timing = commands.add_parser("benchmark", help="measure speed on this hardware")
    timing.add_argument("bundle", type=Path)
    timing.add_argument("video", type=Path)
    watching = commands.add_parser("watch", help="find people, objects and pets; no training")
    seen = watching.add_mutually_exclusive_group()
    seen.add_argument("--camera", type=int, default=0, help="camera number, 0 by default")
    seen.add_argument("--video", type=Path, help="use a recording instead")
    scene_timing = commands.add_parser("benchmark-scene", help="measure watch's speed here")
    scene_timing.add_argument("video", type=Path)
    for command in (watching, scene_timing):
        command.add_argument("--model", choices=list(DETECTORS), default=DEFAULT_DETECTOR)
        command.add_argument("--size", type=int, help="input size in pixels, a multiple of 32")
        command.add_argument("--rate", type=float, default=WATCH_RATE, help="frames a second")
    args = parser.parse_args()

    try:
        if args.command == "benchmark-scene":
            measured = benchmark_scene(args.video, args.model, args.size, args.rate)
            print(json.dumps(measured, indent=2))
            return
        if args.command == "watch":
            detector = SceneDetector(args.model, args.size)
            if args.video:
                scene = Scene(detector, args.video.stem, "video")
                messages = watch_video(scene, video_images(args.video, args.rate))
            else:
                scene = Scene(detector, f"camera_{args.camera}")
                messages = watch_camera(scene, lambda: camera_images(args.camera, args.rate))
            for message in messages:
                print(json.dumps(message), flush=True)
            return
        bundle = Bundle.load(args.bundle)
        if args.command == "benchmark":
            print(json.dumps(benchmark(bundle, args.video), indent=2))
            return
        images = video_images(args.video) if args.video else camera_images(args.camera)
        for event in run(bundle, images):
            at = datetime.now().astimezone().isoformat(timespec="seconds")
            print(json.dumps({"at": at, **event}), flush=True)
    except (BundleError, DetectorError, OSError, ValueError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        pass
