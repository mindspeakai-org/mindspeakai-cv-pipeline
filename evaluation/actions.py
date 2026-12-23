"""What people are said to do with things in a video, and what recognising it costs.

    uv run python evaluation/actions.py VIDEO...            # what happened, and why
    uv run python evaluation/actions.py VIDEO --speed       # with it off and on, in turn

Looks at each video as the Monitor page does with only "Things and hands" switched on, which is
Phase 9C, and prints the events and actions the history would keep. `actions_compare.py` has the
other ways of recognising. Compare them with the video by eye: nothing here says whether they are
right. `--speed` keeps the video's own time, so a slower computer sees fewer frames, as
with a camera; run it with nothing else running, or note the load it prints.
"""

import argparse
import os
import time

import cv2
import numpy as np

from cvpipeline.hands import HandReader
from cvpipeline.interactions import Interactions
from cvpipeline.pose import PoseEstimator
from cvpipeline.room import Action, Event, Room
from cvpipeline.scene import Scene, SceneDetector

LONGEST = 1280  # pixels, as the Monitor page sends


def frames(video: str, rate: float):
    """(milliseconds, picture), about `rate` a second."""
    capture = cv2.VideoCapture(video)
    native = capture.get(cv2.CAP_PROP_FPS) or 30
    step, index = max(1, round(native / rate)), -1
    while capture.grab():
        index += 1
        if index % step == 0:
            _, image = capture.retrieve()
            scale = LONGEST / max(image.shape[:2])
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield round(index / native * 1000), image
    capture.release()


def tell(record) -> None:
    if isinstance(record, Event):
        detail = record.detail or {}
        about = " ".join(str(detail[k]) for k in ("object", "hand", "quality", "to") if k in detail)
        who = f"#{record.track_id}" if record.track_id else ""
        print(f"{record.at / 1000:7.2f}  {who:4}{record.kind:18} {about}")
        for text, seen in detail.get("signs", []):
            print(f"{'':15}{'yes' if seen else '?' if seen is None else 'no':>4}  {text}")


def play(video: str, detector, pose, hands) -> None:
    print(f"\n{video}")
    scene = Scene(detector, "evaluation", source="video")
    room = Room("evaluation", pose, interactions=Interactions(hands))
    actions: dict[str, Action] = {}
    updates = (room.observe(scene.observe(image, ms), image) for ms, image in frames(video, 12))
    for update in (*updates, room.close()):
        for record in update.records:
            tell(record)
            if isinstance(record, Action):
                actions[record.id] = record
    for action in sorted(actions.values(), key=lambda a: a.started_at):
        span = f"{action.started_at / 1000:.1f}-{action.ended_at / 1000:.1f} s"
        print(f"  #{action.track_id} {action.kind} {action.object or ''} {span} {action.quality}")


def speed(video: str, seconds: float, rounds: int, detector, pose, hands) -> None:
    shown = [(ms, image) for ms, image in frames(video, 30) if ms <= seconds * 1000]
    encoded = [(ms, cv2.imencode(".jpg", image, [1, 80])[1]) for ms, image in shown]
    print(f"\n{video}\nload {os.getloadavg()[0]:.1f}, {os.cpu_count()} threads")
    for turn, on in enumerate([True] + [False, True] * rounds):
        length = encoded[-1][0] if turn else min(3000, encoded[-1][0])  # first, models load
        scene = Scene(detector, "speed", source="video")
        room = Room("speed", pose, interactions=Interactions(hands) if on else None)
        took, inside, latest, began = [], [], None, time.monotonic()
        while (now := (time.monotonic() - began) * 1000) < length:
            ms, jpeg = max((e for e in encoded if e[0] <= now), key=lambda e: e[0])
            if ms == latest:
                time.sleep(0.002)  # faster than the video: wait for its next frame
                continue
            latest = ms
            started = time.monotonic()
            image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            update = room.observe(scene.observe(image, ms), image)
            took.append((time.monotonic() - started) * 1000)
            inside.append(update.view["metrics"].get("interaction_ms", 0.0))
        room.close()
        if turn == 0:
            continue
        print(
            f"interactions {'on ' if on else 'off'} {len(took) / (now / 1000):5.1f} frames/s,"
            f" median {np.median(took):4.0f} ms, p95 {np.percentile(took, 95):4.0f} ms,"
            f" of it interactions {np.mean(inside):4.1f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--rounds", type=int, default=2)
    options = parser.parse_args()
    detector, pose, hands = SceneDetector(), PoseEstimator(warm=1), HandReader()
    detector.warm_up(1)
    for video in options.videos:
        if not cv2.VideoCapture(video).isOpened():
            parser.error(f"Could not read {video}")
        if options.speed:
            speed(video, options.seconds, options.rounds, detector, pose, hands)
        else:
            play(video, detector, pose, hands)


if __name__ == "__main__":
    main()
