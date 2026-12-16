"""Run recognition on a device with a camera and no server.

  cvdevice run bundle/               print what happens, as one line of JSON per change
  cvdevice benchmark bundle/ a.mp4   measure whether this hardware is fast enough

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
from .session import Moment, Session

MIN_RATE = 8  # frames per second; below this, quick strokes get blurred together


def camera_images(index: int) -> Iterator[tuple[int, np.ndarray]]:
    """Images from a camera with their time in ms, at no more than RATE a second."""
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
            due = max(due + 1 / RATE, now)
            ok, image = capture.retrieve()
            if ok:
                yield round(now * 1000), image
        raise OSError("The camera stopped")
    finally:
        capture.release()


def video_images(path: Path) -> Iterator[tuple[int, np.ndarray]]:
    """The same, from a file and as fast as possible."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not fps:
        raise OSError(f"Could not open {path}")
    try:
        index, due = 0, 0.0
        while capture.grab():
            now = index / fps
            index += 1
            if now + 1e-6 < due:
                continue
            due += 1 / RATE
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
    args = parser.parse_args()

    try:
        bundle = Bundle.load(args.bundle)
        if args.command == "benchmark":
            print(json.dumps(benchmark(bundle, args.video), indent=2))
            return
        images = video_images(args.video) if args.video else camera_images(args.camera)
        for event in run(bundle, images):
            at = datetime.now().astimezone().isoformat(timespec="seconds")
            print(json.dumps({"at": at, **event}), flush=True)
    except (BundleError, OSError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        pass
