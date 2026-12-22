"""How fast following people is, part by part, with no one, one, two and several people in view.

  uv run python evaluation/human_speed.py FOOTAGE --out human_speed.json \
      [--detector yolox_tiny@416] [--override module.NAME=json] [--threads 4]

`--detector` and `--override` select another configuration for the parts, as in human.py:
Phase 9A's is `--detector yolox_tiny@416` with the overrides of experiment `a0-phase9a`
(PHASE_9A_1.md). `--app` always runs the backend's own default detector.

FOOTAGE as for human.py. Each configuration adds one part to the one before:

1. detector: the shared scene detector alone (what monitoring did before).
2. tracking: and following each person from frame to frame, with the room's state.
3. pose: and each person's body points and posture, on the schedule the backend uses.
4. identity: and face recognition, against one made-up enrolled face, so that every look
   compares faces (nobody in the footage is enrolled).

The complete application, with JPEG frames over the WebSocket, names and history saved, is
measured by `--app`, which runs the backend in this process (it needs the backend installed,
which `uv run --project ../backend` provides).

Frames are 640 pixels along the longer side, so that runs compare with earlier ones (since
Phase 9B the dashboard sends 1280, for the sake of small faces), decoded before
timing, at most --frames of them from each footage, sent one after another as fast as each is
answered. Times are milliseconds of wall-clock time. The machine is shared: the load average
when each run started and ended is recorded beside the numbers.
"""

import argparse
import json
import os
import resource
import statistics
import time
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import cv2
import numpy as np
from human import _override

from cvpipeline.device import video_images
from cvpipeline.faces import FaceReader
from cvpipeline.pose import PoseEstimator
from cvpipeline.room import Room
from cvpipeline.scene import DEFAULT_DETECTOR, DETECTORS, Scene, SceneDetector

LONGEST = 640
CONFIGURATIONS = ("detector", "tracking", "pose", "identity")


def footage(root: Path, limit: int) -> dict[str, list[tuple[int, np.ndarray]]]:
    """Up to `limit` frames, at 10 a second, with nobody, one, two and seven people in view.

    Frames are shrunk as they are read, so a long or large video never fills the memory.
    """
    caviar = root / "videos/caviar"
    nobody = (  # frames in which CAVIAR's labels have nobody
        (caviar / "EnterExitCrossingPaths1front.mpg", caviar / "feecp1gt.xml"),
        (
            root / "videos/stage3-15/caviar/caviar_Meet_WalkTogether1.mpg",
            root / "videos/stage3-15/caviar/mwt1gt.xml",
        ),
        (
            root / "videos/stage3-15/caviar/caviar_OneLeaveShopReenter1cor.mpg",
            root / "videos/stage3-15/caviar/colsr1gt.xml",
        ),
    )
    gmdcsa24 = root / "videos/stage2-public/gmdcsa24/Subject 1/ADL"
    sets = {
        "nobody": [
            frame
            for video, labels in nobody
            for frame in _read(video, limit, _empty_frames(labels))
        ],
        "one": [
            frame
            for clip in ("01", "02", "03", "04")
            for frame in _read(gmdcsa24 / f"{clip}.mp4", limit)
        ],
        "two": _read(root / "videos/stage2-two-person/pexels_4008311.mp4", limit),
        "seven": _read(root / "videos/stage3-public/24441/mixkit_24441.mp4", limit),
    }
    # Timed afresh at 10 a second: some sets join several clips.
    return {
        name: [(100 * i, image) for i, image in enumerate(frames[:limit])]
        for name, frames in sets.items()
    }


def _empty_frames(labels: Path) -> set[int]:
    return {
        int(frame.get("number"))
        for frame in ElementTree.parse(labels).getroot().iter("frame")
        if not list(frame.iter("object"))
    }


def _read(video: Path, limit: int, only: set[int] | None = None) -> list[np.ndarray]:
    """At most `limit` frames, shrunk; with `only`, just those frame numbers (at 25 a second)."""
    found = []
    for time_ms, image in video_images(video, 10):
        if only is None or round(time_ms * 25 / 1000) in only:
            found.append(_small(image))
            if len(found) == limit:
                break
    return found


def _small(image: np.ndarray) -> np.ndarray:
    scale = min(1, LONGEST / max(image.shape[:2]))
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _rss_mb() -> float:
    with open("/proc/self/statm") as statm:
        return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def measure(detector, poses, faces, configuration: str, frames: list) -> dict:
    scene = Scene(detector, "speed", source="video")
    gallery = {1: np.random.default_rng(0).normal(size=(1, 128)).astype(np.float32)}
    room = None
    if configuration != "detector":
        room = Room(
            f"speed-{configuration}",
            poses if configuration in ("pose", "identity") else None,
            faces if configuration == "identity" else None,
            lambda: gallery,
        )
    totals, parts = [], {"inference_ms": [], "tracking_ms": [], "pose_ms": [], "face_ms": []}
    people = []
    rss_before = _rss_mb()
    cpu_before, wall_before = time.process_time(), time.perf_counter()
    for time_ms, image in frames:
        started = time.perf_counter()
        seen = scene.observe(image, time_ms)
        if room is not None:
            view = room.observe(seen, image).view
            for name in ("tracking_ms", "pose_ms", "face_ms"):
                parts[name].append(view["metrics"][name])
        totals.append((time.perf_counter() - started) * 1000)
        parts["inference_ms"].append(seen.inference_ms)
        people.append(len(seen.people))
    wall = time.perf_counter() - wall_before
    cpu = time.process_time() - cpu_before
    if room is not None:
        room.close()
    return {
        "frames": len(frames),
        "people_seen_median": statistics.median(people) if people else 0,
        "fps": round(len(frames) / wall, 1),
        "total_ms": _spread(totals),
        **{name: _spread(values) for name, values in parts.items() if values},
        "cpu_cores_busy": round(cpu / wall, 2),
        "rss_mb_before": round(rss_before, 1),
        "rss_mb_after": round(_rss_mb(), 1),
    }


def app(sets: dict) -> dict:
    """The backend in this process: JPEGs over /monitor, names, history saved to SQLite."""
    import struct
    import tempfile

    from demo_api.app import create_app
    from demo_api.history import History
    from fastapi.testclient import TestClient

    writes = []
    save = History.save

    def counted(self, *args, **kw):
        writes.append(time.perf_counter())
        return save(self, *args, **kw)

    History.save = counted
    found = {}
    with tempfile.TemporaryDirectory() as folder, TestClient(create_app(Path(folder))) as client:
        for name, frames in sets.items():
            quality = [cv2.IMWRITE_JPEG_QUALITY, 80]  # as the dashboard sends them
            jpegs = [cv2.imencode(".jpg", image, quality)[1].tobytes() for _, image in frames]
            trips, sizes = [], []
            writes.clear()
            rss_before = _rss_mb()
            cpu_before, wall_before = time.process_time(), time.perf_counter()
            with client.websocket_connect(f"/monitor?camera_id=speed-{name}") as socket:
                now = 1_766_102_400_000
                for (time_ms, _), jpeg in zip(frames, jpegs, strict=True):
                    started = time.perf_counter()
                    socket.send_bytes(struct.pack("<d", now + time_ms) + jpeg)
                    reply = socket.receive_json()
                    trips.append((time.perf_counter() - started) * 1000)
                    sizes.append(len(json.dumps(reply)))
                human = client.get("/monitor").json()["human"]
            wall = time.perf_counter() - wall_before
            cpu = time.process_time() - cpu_before
            found[name] = {
                "frames": len(trips),
                "fps": round(len(trips) / wall, 1),
                "round_trip_ms": _spread(trips),
                "reply_bytes_median": statistics.median(sizes),
                "cpu_cores_busy": round(cpu / wall, 2),
                "rss_mb_before": round(rss_before, 1),
                "rss_mb_after": round(_rss_mb(), 1),
                "database_writes": len(writes),
                "database_writes_per_minute_watched": round(len(writes) / (len(trips) / 600), 1),
                "human": human,
            }
            print("app", name, found[name]["round_trip_ms"], flush=True)
    History.save = save
    return found


def _spread(values: list[float]) -> dict:
    return {
        "median": round(statistics.median(values), 1),
        "p95": round(float(np.percentile(values, 95)), 1),
        "mean": round(statistics.fmean(values), 1),
    }


def _load() -> str:
    return " ".join(f"{v:.2f}" for v in os.getloadavg())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("footage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--app", action="store_true", help="also the complete application")
    parser.add_argument("--detector", default=f"{DEFAULT_DETECTOR}@{DETECTORS[DEFAULT_DETECTOR]}")
    parser.add_argument("--override", action="append", default=[], help="module.NAME=json")
    parser.add_argument("--threads", type=int, help="OpenCV's threads; all if unset")
    args = parser.parse_args()
    if args.threads:
        cv2.setNumThreads(args.threads)
    model, _, size = args.detector.partition("@")
    found = {
        "load_at_start": _load(),
        "detector": args.detector,
        "overrides": dict(_override(text) for text in args.override),
        "threads": args.threads,
    }
    sets = footage(args.footage, args.frames)
    detector = SceneDetector(model, int(size) if size else None)
    poses, faces = PoseEstimator(warm=2), FaceReader()
    for name, frames in sets.items():
        measure(detector, poses, faces, "pose", frames[:5])  # warm up
        for configuration in CONFIGURATIONS:
            result = measure(detector, poses, faces, configuration, frames)
            found[f"{configuration}/{name}"] = result
            print(configuration, name, result["total_ms"], flush=True)
    if args.app:
        found["app"] = app(sets)
    found["load_at_end"] = _load()
    found["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    args.out.write_text(json.dumps(found, indent=2) + "\n")
    print(json.dumps(found, indent=2))


if __name__ == "__main__":
    main()
