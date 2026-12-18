"""What activity recognition costs on this machine, after the landmarks are found.

    uv run python evaluation/cost.py CACHE --bundle-out /tmp/bundle

Trains the product's activity model on the usable development clips (never TEST), then times:
describing one window of movement (features.latest), classifying it, and LiveRecognizer.add() for
every frame of joined held-out-style streams, with CPU time, peak memory and the model's size on
disk. Finding the landmarks themselves costs far more; for that, run the device benchmark with the
bundle this writes:

    uv run cvdevice benchmark /tmp/bundle some_video.mp4
"""

import argparse
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

import benchmark
import hmdb
import numpy as np
import streams

from cvpipeline import activity
from cvpipeline.bundle import Bundle
from cvpipeline.extract import Frame
from cvpipeline.features import WINDOW, Track, latest
from cvpipeline.live import LiveRecognizer
from cvpipeline.style import StyleModel


def milliseconds(values: list[float]) -> dict:
    found = np.array(values) * 1000
    return {
        "median": round(float(np.median(found)), 3),
        "p95": round(float(np.percentile(found, 95)), 3),
        "count": len(found),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--clips", type=int, default=120, help="development clips to replay")
    parser.add_argument("--bundle-out", type=Path, help="also save the model as a device bundle")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()

    clips = benchmark.part_of(hmdb.load(args.cache), "dev")
    method = benchmark.method("baseline")
    train = [c for c in clips if c.usable and c.role in ("activity", "background")]
    started = time.perf_counter()
    model, _ = activity.train(benchmark.examples_of(train, method))
    training_seconds = time.perf_counter() - started

    bundle = Bundle(model, StyleModel({}, {}), {}, {})
    with tempfile.TemporaryDirectory() as folder:
        target = args.bundle_out or Path(folder)
        bundle.save(target)
        size = sum(f.stat().st_size for f in target.iterdir())

    rng = np.random.default_rng(0)
    replayed = [clips[i] for i in rng.choice(len(clips), size=args.clips, replace=False)]
    describe, classify = [], []
    for clip in replayed:
        track = Track.from_clip(clip.landmarks())
        for end in np.arange(WINDOW, track.times[-1], 0.5):
            inside = track.times <= end
            part = Track(track.times[inside], track.pose[inside], track.hands[inside], track.aspect)
            t0 = time.perf_counter()
            x = latest(part)
            describe.append(time.perf_counter() - t0)
            if x is not None:
                t0 = time.perf_counter()
                model.predict(x[None])
                classify.append(time.perf_counter() - t0)

    track, _ = streams.joined(replayed, "full")
    recognizer = LiveRecognizer(model)
    per_frame = []
    wall, cpu = time.perf_counter(), time.process_time()
    for i, seconds in enumerate(track.times):
        frame = Frame(track.pose[i], np.full((33, 3), np.nan), track.hands[i], 1)
        t0 = time.perf_counter()
        recognizer.add(frame, float(seconds), track.aspect)
        per_frame.append(time.perf_counter() - t0)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "machine": {"processor": platform.processor() or platform.machine(), "python": sys.version},
        "training": {"clips": len(train), "seconds": round(training_seconds, 2)},
        "model_bytes_on_disk": size,
        "describe_window_ms": milliseconds(describe),
        "classify_window_ms": milliseconds(classify),
        "live_add_per_frame_ms": milliseconds(per_frame),
        "live_stream": {
            "seconds_of_video": round(float(track.times[-1] - track.times[0]), 1),
            "frames": len(per_frame),
            "frames_per_second_processed": round(len(per_frame) / wall, 1),
            "cpu_share_of_one_core": round(cpu / wall, 2),
        },
        "peak_memory_mb": round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cost.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
