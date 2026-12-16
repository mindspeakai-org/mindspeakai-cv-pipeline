"""Convert browser recordings into a predictable format."""

import subprocess
from pathlib import Path

FPS = 30
MAX_SECONDS = 60  # longer is never a take, and would hold up everyone else's
MAX_SIDE = 1920  # pixels


class VideoError(Exception):
    """The file could not be read as video."""


def transcode(source: Path, target: Path) -> None:
    """Convert to constant frame rate H.264.

    Browser recordings have a variable frame rate and often no duration, which breaks seeking
    and makes frame numbers useless as timestamps. After this, frame i is at i / FPS seconds.
    Anything very long is cut short and anything very large is shrunk.
    """
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        # Uploads are untrusted: only read local files, never follow URLs in playlists.
        "-protocol_whitelist", "file",
        "-i", str(source),
        "-map", "0:v:0", "-an", "-map_metadata", "-1",
        "-t", str(MAX_SECONDS),
        "-vf", f"fps={FPS},scale=w='min(iw,{MAX_SIDE})':h='min(ih,{MAX_SIDE})'"
        ":force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(target),
    ]  # fmt: skip
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise VideoError("Converting the video took too long") from error
    except subprocess.CalledProcessError as error:
        raise VideoError(f"Could not read video: {error.stderr.strip()[-300:]}") from error
