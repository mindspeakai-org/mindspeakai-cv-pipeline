"""Check that everything monitoring needs is here, and say how to fix what isn't.

cvdoctor               # check
cvdoctor --fetch-gles  # also fetch MediaPipe's library, without sudo (Debian and Ubuntu)
cvdoctor --download    # also download missing models now, instead of on first use
"""

import argparse
import hashlib
import importlib.metadata
import os
import shutil
import sys
from contextlib import contextmanager

from . import gles
from .models import MODELS, ensure_model, model_path
from .scene import DEFAULT_DETECTOR

# What monitoring loads, and what of that it does without if it must: it recognises less then
NEEDED = (DEFAULT_DETECTOR, "pose", "hand", "face_detector", "face_embedder")
OPTIONAL = ("movinet_a0",)


def needed(what: str) -> bool:
    """Whether monitoring can't do without something that was checked."""
    return what not in {f"model {name}" for name in OPTIONAL}


def checks(download: bool = False) -> list[tuple[str, bool, str]]:
    """(what, fine, detail or how to fix it), for everything monitoring uses."""
    found = [("python", sys.version_info >= (3, 12), sys.version.split()[0])]
    for package in ("opencv-python-headless", "mediapipe", "numpy"):
        try:
            found.append((package, True, importlib.metadata.version(package)))
        except importlib.metadata.PackageNotFoundError:
            found.append((package, False, "not installed: run `uv sync` in pipeline/"))
    try:
        gles.ensure()
        found.append(("libGLESv2 (for MediaPipe)", True, "found"))
    except gles.MissingLibrary as error:
        found.append(("libGLESv2 (for MediaPipe)", False, str(error)))
    ffmpeg = shutil.which("ffmpeg")
    install = "not installed: `sudo apt install ffmpeg` (macOS: brew)"
    found.append(("ffmpeg", bool(ffmpeg), "found" if ffmpeg else install))
    for name in (*NEEDED, *OPTIONAL):
        path = model_path(name)
        if path.exists() and _sha256(path) != MODELS[name][1]:
            if not download:
                fix = "damaged: run `cvdoctor --download` to fetch it again"
                found.append((f"model {name}", False, fix))
                continue
            path.unlink()  # only ever our own download, fetched again just below
        if download and not path.exists():
            try:
                path = ensure_model(name)
            except Exception as error:  # network or checksum: report, don't stop
                found.append((f"model {name}", False, f"download failed: {error}"))
                continue
        present = path.exists()
        missing = "not downloaded yet: run `cvdoctor --download` with internet access"
        found.append((f"model {name}", present, "found" if present else missing))
    if all(fine for what, fine, _ in found if what.startswith(("libGLES", "mediapipe"))):
        try:
            from .pose import landmarker

            with _quiet():
                landmarker().close()
            found.append(("pose landmarker starts", True, "yes"))
        except Exception as error:  # whatever MediaPipe raises: report it
            found.append(("pose landmarker starts", False, f"{type(error).__name__}: {error}"))
    return found


def _sha256(path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@contextmanager
def _quiet():
    """Hide MediaPipe's own logging, which its C++ writes straight to stderr, while it starts.
    A failure still reaches the report: as the exception it raises."""
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with open(os.devnull, "w") as null:
            os.dup2(null.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fetch-gles", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.fetch_gles:
        print(f"Fetched {gles.fetch()}")
    found = checks(args.download)
    for what, fine, detail in found:
        mark = "ok" if fine else "MISSING" if needed(what) else "note"
        print(f"{mark:8} {what:28} {detail}")
    sys.exit(0 if all(fine or not needed(what) for what, fine, _ in found) else 1)


if __name__ == "__main__":
    main()
