"""ST-GCN++ embeddings of cached landmarks, for comparison only. Not part of the product.

Needs PyTorch and the ST-GCN++ port and checkpoint from the Home Tower project (MMAction2's
NTU60 2D-keypoint model, trained on NTU RGB+D, which is released for non-commercial research).
Run it with that project's Python, which has PyTorch, so this package needn't:

    ~/t1/.venv/bin/python evaluation/stgcn_embed.py CACHE --t1 ~/t1/src --weights CHECKPOINT

For every clip, every window that features.windows() could produce (WINDOW seconds, every STEP
seconds, from the first frame) gets the network's 256-number embedding, written next to the
clip's landmarks as stgcn.npz. MediaPipe's 33 points are reduced to the 17 COCO joints the
network was trained on, centred and scaled by the shoulders (half the people here have no legs in
view, so the body's height can't be used).
"""

import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

RATE, WINDOW, STEP, MIN_WINDOW = 15, 2.0, 0.5, 1.5  # as in cvpipeline.features
NET_HZ, CLIP_LEN = 30, 100
# MediaPipe pose index for each COCO joint: nose, eyes, ears, shoulders, elbows, wrists, hips,
# knees, ankles. Both use the person's own left and right.
COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
SHOULDER_PIXELS = 0.8 * 540 * 0.26  # a typical NTU60 person's shoulder width, in its picture
VISIBLE = 0.5
TORSO = 1.4  # shoulder widths from mid-shoulders down to mid-hips
EMBEDDING_WIDTH = 256


def load_embeddings(path: Path, spans: list[tuple[float, float]], digest: str | None = None):
    """Validate row identity before pairing a cached embedding with a motion window."""
    expected = np.asarray(spans).reshape(-1, 2)
    try:
        with np.load(path, allow_pickle=False) as data:
            actual, embeddings, ok = data["spans"], data["embeddings"], data["ok"]
            if digest and "checkpoint" in data and data["checkpoint"].item() != digest:
                raise ValueError("checkpoint changed")
        # Allow one microsecond of rounding, far below a 15 Hz sample.
        if (
            actual.shape != expected.shape
            or actual.dtype.kind not in "fiu"
            or not np.allclose(actual, expected, rtol=0, atol=1e-6)
        ):
            raise ValueError("window timestamps differ")
        if ok.shape != (len(expected),) or ok.dtype != np.bool_:
            raise ValueError("invalid embedding mask")
        if embeddings.shape != (len(expected), EMBEDDING_WIDTH) or embeddings.dtype.kind != "f":
            raise ValueError("invalid embedding dimensions or type")
        if not np.isfinite(embeddings[ok]).all():
            raise ValueError("non-finite embedding")
    except (BadZipFile, OSError, EOFError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}. Regenerate with stgcn_embed.py") from error
    return embeddings, ok


def windows_of(times: np.ndarray) -> list[tuple[float, float]]:
    """(start, end) of each window, as features.windows() lays them out."""
    if len(times) < 2:
        return []
    total = int(np.floor((times[-1] - times[0]) * RATE + 1e-6)) + 1
    size, step = round(WINDOW * RATE), round(STEP * RATE)
    if total < size:
        starts = [0] if total >= round(MIN_WINDOW * RATE) else []
        size = total
    else:
        starts = range(0, total - size + 1, step)
    return [(times[0] + s / RATE, times[0] + (s + size - 1) / RATE) for s in starts]


def prepare(times, pose, aspect, start, end) -> np.ndarray:
    """(CLIP_LEN, 17, 3) network input for one window."""
    inside = (times >= start - 1e-6) & (times <= end + 1e-6)
    t, joints = times[inside], pose[inside][:, COCO]
    grid = np.arange(start, end + 1e-6, 1 / NET_HZ)
    out = np.zeros((len(grid), 17, 3), np.float32)
    xy = joints[:, :, :2] * [aspect, 1.0]
    # Joints MediaPipe guessed rather than saw (legs out of view) are left out, as a low-confidence
    # joint would be: given to the network, made-up legs read as kicking.
    seen = np.isfinite(xy).all(axis=2) & (np.nan_to_num(joints[:, :, 3]) >= VISIBLE)
    for j in range(17):
        if seen[:, j].sum() >= 2:
            for c in range(2):
                out[:, j, c] = np.interp(grid, t[seen[:, j]], xy[seen[:, j], j, c])
            out[:, j, 2] = np.interp(grid, t[seen[:, j]], np.nan_to_num(joints[seen[:, j], j, 3]))
    if not (out[:, 5:7, 2] > 0).all():
        return out[:0]
    shoulders = out[:, 5:7, :2]
    width = np.median(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1))
    if not width > 1e-3:
        return out[:0]
    centre = np.median(shoulders.mean(axis=1), axis=0) + [0, TORSO * width]
    scale = SHOULDER_PIXELS / width
    missing = out[:, :, 2] == 0
    out[:, :, 0] = (out[:, :, 0] - centre[0]) * scale / 960
    out[:, :, 1] = (out[:, :, 1] - centre[1]) * scale / 540
    out[missing] = 0
    steps = len(out)
    index = (
        np.arange(CLIP_LEN) % steps if steps < CLIP_LEN else np.arange(CLIP_LEN) * steps // CLIP_LEN
    )
    return out[index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--t1", type=Path, required=True, help="Home Tower's src folder")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    sys.path.insert(0, str(args.t1))
    import torch
    from home_tower import stgcn

    torch.set_num_threads(args.threads)
    model, digest = stgcn.load_model(args.weights)
    clips = sorted(args.cache.glob("*/*/landmarks.npz"))
    for number, path in enumerate(clips, 1):
        target = path.with_name("stgcn.npz")
        with np.load(path, allow_pickle=False) as data:
            pose = data["pose"].astype(np.float64)
            fps, width, height = float(data["fps"]), int(data["width"]), int(data["height"])
        times = np.arange(len(pose)) / fps
        spans = windows_of(times)
        if target.exists():
            try:
                load_embeddings(target, spans, digest)
            except ValueError as error:
                print(error, file=sys.stderr)
            else:
                continue
        inputs = [prepare(times, pose, width / height, *span) for span in spans]
        embeddings = np.zeros((len(spans), EMBEDDING_WIDTH), np.float32)
        ok = np.array([len(x) == CLIP_LEN for x in inputs], bool)
        if ok.any():
            batch = torch.from_numpy(np.stack([x for x in inputs if len(x)]))[:, None]
            with torch.inference_mode():
                embeddings[ok] = np.concatenate(
                    [model(batch[i : i + 32]).numpy() for i in range(0, len(batch), 32)]
                )
        with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            pending = Path(temp.name)
            try:
                np.savez(
                    temp,
                    embeddings=embeddings,
                    ok=ok,
                    spans=np.array(spans).reshape(-1, 2),
                    checkpoint=digest,
                )
                temp.flush()
                load_embeddings(pending, spans, digest)
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
        if number % 50 == 0:
            print(f"{number}/{len(clips)}", flush=True)


if __name__ == "__main__":
    main()
