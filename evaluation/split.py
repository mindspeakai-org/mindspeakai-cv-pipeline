"""Set aside the final test sources of HMDB51, once, before any candidate is compared.

    uv run python evaluation/split.py VIDEOS evaluation/split.json

Whole source videos go to one side. Of each class's sources, a fifth (at least one) are TEST;
every candidate is chosen by cross-validation on DEV alone. Run only once: the file is committed
so that the split can't drift towards a result.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hmdb import parse

TEST_SHARE = 0.2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: the split is made once")

    rng = np.random.default_rng(0)
    test: set[str] = set()
    sources_of: dict[str, set[str]] = {}
    for video in sorted(args.videos.glob("*/*.avi")):
        label = video.parent.name
        sources_of.setdefault(label, set()).add(parse(video.stem, label)["source"])
    for label in sorted(sources_of):
        sources = sorted(sources_of[label])
        already = len(test & set(sources))
        wanted = max(1, round(TEST_SHARE * len(sources))) - already
        free = [s for s in sources if s not in test]
        test |= set(rng.choice(free, size=max(wanted, 0), replace=False).tolist())
    everything = set().union(*sources_of.values())
    args.out.write_text(
        json.dumps({"test": sorted(test), "dev": sorted(everything - test)}, indent=0)
    )
    print(f"{len(everything)} sources: {len(test)} test, {len(everything - test)} dev")


if __name__ == "__main__":
    main()
