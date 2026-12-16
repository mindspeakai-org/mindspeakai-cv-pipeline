import cv2
import numpy as np
import pytest

from cvpipeline.video import FPS, VideoError, transcode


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
