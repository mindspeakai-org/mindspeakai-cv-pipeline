import subprocess

import cv2
import numpy as np
import pytest

from cvpipeline import video
from cvpipeline.video import FPS, Interrupted, VideoError, transcode


def test_rejects_files_that_are_not_video(tmp_path):
    source = tmp_path / "fake.webm"
    source.write_text("not a video")
    with pytest.raises(VideoError):
        transcode(source, tmp_path / "out.mp4")


def test_output_has_constant_frame_rate(tmp_path):
    source = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 15, (321, 241))
    for i in range(30):
        writer.write(np.full((241, 321, 3), i * 8, dtype=np.uint8))
    writer.release()

    transcode(source, tmp_path / "out.mp4")
    capture = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert capture.get(cv2.CAP_PROP_FPS) == FPS
    assert abs(capture.get(cv2.CAP_PROP_FRAME_COUNT) - 2 * FPS) <= 1


def test_very_long_or_large_uploads_are_cut_down(tmp_path):
    source = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1080, 2400))
    for _ in range(30):
        writer.write(np.zeros((2400, 1080, 3), dtype=np.uint8))
    writer.release()

    transcode(source, tmp_path / "out.mp4", max_seconds=1)
    capture = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) <= FPS + 1
    assert capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == 1920
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 864


def test_being_stopped_is_not_the_videos_fault(tmp_path, monkeypatch):
    source = tmp_path / "in.mp4"
    long = "testsrc=size=1920x1080:rate=30:duration=20"
    make = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", long, "-preset", "ultrafast"]
    subprocess.run([*make, str(source)], check=True)
    real = subprocess.run
    stop = ["timeout", "--preserve-status", "--signal=TERM", "0.5"]  # as Ctrl+C on the program
    monkeypatch.setattr(video.subprocess, "run", lambda c, **kw: real([*stop, *c], **kw))
    with pytest.raises(Interrupted):
        transcode(source, tmp_path / "out.mp4")
