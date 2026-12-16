"""Process one video from the command line: cvpipeline input.webm output_dir/"""

import argparse
import json
from pathlib import Path

from .extract import extract
from .quality import check
from .video import transcode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--background", action="store_true", help="hands don't need to be in view")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    video = args.output / "video.mp4"
    transcode(args.video, video)
    clip = extract(video)
    clip.save(args.output / "landmarks.npz")
    print(json.dumps(check(clip, needs_hands=not args.background).to_dict(), indent=2))
