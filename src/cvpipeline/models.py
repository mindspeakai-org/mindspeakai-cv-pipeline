"""Download and verify the pretrained MediaPipe models."""

import hashlib
import os
import urllib.request
from pathlib import Path

_BASE = "https://storage.googleapis.com/mediapipe-models"

# name -> (url, sha256). Versions are pinned so landmarks stay comparable across recordings.
MODELS = {
    "pose": (
        f"{_BASE}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    ),
    "hand": (
        f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
}


def models_dir() -> Path:
    default = Path.home() / ".cache" / "cvpipeline" / "models"
    return Path(os.environ.get("CVPIPELINE_MODELS", default))


def ensure_model(name: str) -> Path:
    """Return the local path of a model, downloading it on first use."""
    url, expected = MODELS[name]
    path = models_dir() / url.rsplit("/", 1)[1]
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Checksum mismatch for {name} model: got {actual}")
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_bytes(data)
    partial.replace(path)
    return path
