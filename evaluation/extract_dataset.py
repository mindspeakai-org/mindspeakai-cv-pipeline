"""Find landmarks in every clip of a public dataset, the way the backend does for a recording.

Each clip is converted like an upload (video.transcode), its landmarks extracted and its quality
checked. Results are cached, so a run can be stopped and started again:

    uv run python evaluation/extract_dataset.py VIDEOS CACHE --workers 3

VIDEOS holds one folder per class. CACHE gets the same folders, with landmarks.npz and quality.json
per clip. Videos are read, never changed.
"""

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from cvpipeline.extract import extract
from cvpipeline.quality import check
from cvpipeline.video import VideoError, transcode

VIDEO_TYPES = {".avi", ".mp4", ".webm", ".mov", ".mkv"}


def process(video: Path, target: Path) -> dict:
    target.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as scratch:
            converted = Path(scratch) / "video.mp4"
            transcode(video, converted)
            clip = extract(converted)
    except VideoError as error:
        result = {"error": str(error)}
    else:
        clip.save(target / "landmarks.npz")
        quality = check(clip)
        result = {
            "quality": quality.to_dict(),
            "frames": clip.frames,
            "width": clip.width,
            "height": clip.height,
            "seconds_per_frame": (time.perf_counter() - started) / max(clip.frames, 1),
        }
    (target / "quality.json").write_text(json.dumps(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    todo = []
    for video in sorted(args.videos.glob("*/*")):
        if video.suffix.lower() not in VIDEO_TYPES:
            continue
        target = args.cache / video.parent.name / video.stem
        if not (target / "quality.json").exists():
            todo.append((video, target))
    print(f"{len(todo)} clips to process", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(process, video, target): video for video, target in todo}
        for done, job in enumerate(as_completed(jobs), 1):
            result = job.result()
            ok = result.get("quality", {}).get("ok")
            print(f"{done}/{len(todo)} {jobs[job].name} usable={ok}", flush=True)


if __name__ == "__main__":
    main()
