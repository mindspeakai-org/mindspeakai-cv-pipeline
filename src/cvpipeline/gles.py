"""MediaPipe's one system library on Linux, libGLESv2, found without LD_LIBRARY_PATH.

MediaPipe's own library needs `libGLESv2.so.2` even when it runs on the CPU, and some systems
have it only inside a snap, or not at all (WSL's Ubuntu without Mesa). Once one copy is loaded,
the system's loader hands that copy to MediaPipe, whatever folder it came from, so `ensure`
loads the first it finds:

1. the system's own (`libgles2` on Debian and Ubuntu);
2. the file named by `CVPIPELINE_GLES`;
3. a copy fetched by `cvdoctor --fetch-gles` into the cache, next to the models;
4. one inside any installed snap (`mesa-2404` and the like).

`fetch` gets the Debian or Ubuntu package with `apt-get download`, which needs no sudo, and
unpacks only the library. Nothing else on the system changes.
"""

import ctypes
import glob
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .models import models_dir

LIBRARY = "libGLESv2.so.2"
DISPATCH = "libGLdispatch.so.0"  # what libGLESv2 needs in turn (libglvnd0)
SNAPS = f"/snap/*/current/usr/lib/{platform.machine()}-linux-gnu/{LIBRARY}"
HELP = (
    f"MediaPipe needs {LIBRARY}, which wasn't found. Install it with `sudo apt install "
    "libgles2`, or without sudo run `cvdoctor --fetch-gles` (Debian and Ubuntu), or set "
    "CVPIPELINE_GLES to the file's path."
)

_loaded: str | None = None  # where the library came from, once loaded


class MissingLibrary(RuntimeError):
    """MediaPipe's library can't be loaded on this system."""


def libs_dir() -> Path:
    return models_dir().parent / "libs"


def places() -> list[Path]:
    """Where to look after the system's own, in order."""
    found = [Path(os.environ["CVPIPELINE_GLES"])] if os.environ.get("CVPIPELINE_GLES") else []
    snaps = sorted(glob.glob(SNAPS), key=lambda p: ("/snap/mesa" not in p, p))  # Mesa's first
    return [*found, libs_dir() / LIBRARY, *(Path(p) for p in snaps)]


def ensure() -> str:
    """Load the library once, if this system needs it. Returns where it came from.

    Raises MissingLibrary, saying how to get it, if it is nowhere to be found.
    """
    global _loaded
    if _loaded is not None:
        return _loaded
    if not sys.platform.startswith("linux"):
        _loaded = "not needed"
        return _loaded
    try:
        ctypes.CDLL(LIBRARY)
        _loaded = "system"
        return _loaded
    except OSError:
        pass
    for place in places():
        if not place.is_file():
            continue
        try:
            if place.parent == libs_dir() and (place.parent / DISPATCH).is_file():
                _dispatch(place.parent / DISPATCH)
            ctypes.CDLL(str(place), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
        _loaded = str(place)
        return _loaded
    raise MissingLibrary(HELP)


def _dispatch(fetched: Path) -> None:
    """The system's libGLdispatch if it has one, else the copy fetched with the library. (A
    snap's own copy is never used: it may need a newer C library than the system's.)"""
    try:
        ctypes.CDLL(DISPATCH, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        ctypes.CDLL(str(fetched), mode=ctypes.RTLD_GLOBAL)


def fetch() -> Path:
    """Download the library from the system's package archive into the cache, without sudo."""
    for tool in ("apt-get", "dpkg-deb"):
        if shutil.which(tool) is None:
            raise MissingLibrary(f"{tool} isn't available: install libgles2 another way.")
    packages = ["libgles2"]
    try:
        ctypes.CDLL(DISPATCH)
    except OSError:
        packages.append("libglvnd0")
    target = libs_dir()
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["apt-get", "download", *packages], cwd=folder, check=True)
        for package in Path(folder).glob("*.deb"):
            subprocess.run(["dpkg-deb", "-x", str(package), str(Path(folder) / "root")], check=True)
        for name in (LIBRARY, DISPATCH):
            for found in Path(folder, "root").rglob(name):
                shutil.copy2(found.resolve(), target / name)  # the file, not the link
    if not (target / LIBRARY).is_file():
        raise MissingLibrary(f"The libgles2 package held no {LIBRARY}.")
    return target / LIBRARY
