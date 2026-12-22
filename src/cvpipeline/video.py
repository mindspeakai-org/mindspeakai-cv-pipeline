"""Convert browser recordings into a predictable format."""

import subprocess
from pathlib import Path

FPS = 30
MAX_SECONDS = 60  # longer is never a take, and would hold up everyone else's
MAX_SIDE = 1920  # pixels


class VideoError(Exception):
    """The file could not be read as video."""


class Interrupted(RuntimeError):
    """The program was stopped during a conversion: nothing is wrong with the video."""


def transcode(
    source: Path, target: Path, max_seconds: float = MAX_SECONDS, max_side: int = MAX_SIDE
) -> None:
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
        "-t", str(max_seconds),
        "-vf", f"fps={FPS},scale=w='min(iw,{max_side})':h='min(ih,{max_side})'"
        ":force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(target),
    ]  # fmt: skip
    allowed = max(300, 2 * max_seconds)
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=allowed)
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise VideoError("Converting the video took too long") from error
    except subprocess.CalledProcessError as error:
        if error.returncode == 255:  # how it ends when told to stop, as Ctrl+C tells it too
            raise Interrupted("Converting the video was interrupted") from error
        raise VideoError(f"Could not read video: {error.stderr.strip()[-300:]}") from error
