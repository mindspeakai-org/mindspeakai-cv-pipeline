"""Run pose and hand detection over a clip."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from . import gles
from .landmarks import LEFT, RIGHT, SHOULDERS, WRISTS, ClipLandmarks
from .models import ensure_model
from .network import keep_local
from .video import VideoError

MAX_PEOPLE = 2


@dataclass
class Frame:
    """Landmarks for one image. Arrays have the same layout as in ClipLandmarks."""

    pose: np.ndarray
    pose_world: np.ndarray
    hands: np.ndarray
    people: int


class Detector:
    """Finds landmarks in a stream of images. Use one per video or camera."""

    def __init__(self):
        gles.ensure()
        keep_local()
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ensure_model("pose"))),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=MAX_PEOPLE,
            )
        )
        self._hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ensure_model("hand"))),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2 * MAX_PEOPLE,
            )
        )

    def __enter__(self) -> "Detector":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self._pose.close()
        self._hands.close()

    def detect(self, bgr: np.ndarray, time_ms: int) -> Frame:
        """time_ms must increase with every call."""
        height, width = bgr.shape[:2]
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        )
        pose, world, people = _main_person(self._pose.detect_for_video(image, time_ms))
        found = [
            _points(hand) for hand in self._hands.detect_for_video(image, time_ms).hand_landmarks
        ]
        return Frame(pose, world, assign_hands(pose, found, width / height), people)


def extract(video: Path) -> ClipLandmarks:
    """Extract landmarks from a constant frame rate video (see video.transcode)."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not fps:
        raise VideoError("Could not open video")

    frames: list[Frame] = []
    width = height = 0
    try:
        with Detector() as detector:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                height, width = image.shape[:2]
                frames.append(detector.detect(image, round(len(frames) * 1000 / fps)))
    finally:
        capture.release()

    if not frames:
        raise VideoError("Video has no frames")
    return ClipLandmarks(
        fps=fps,
        width=width,
        height=height,
        pose=np.array([f.pose for f in frames], dtype=np.float32),
        pose_world=np.array([f.pose_world for f in frames], dtype=np.float32),
        hands=np.array([f.hands for f in frames], dtype=np.float32),
        people=np.array([f.people for f in frames], dtype=np.int16),
    )


def _points(landmarks) -> np.ndarray:
    return np.array([[p.x, p.y, p.z] for p in landmarks])


def _main_person(result) -> tuple[np.ndarray, np.ndarray, int]:
    """Pick the person who appears largest, and count distinct people."""
    if not result.pose_landmarks:
        return np.full((33, 4), np.nan), np.full((33, 3), np.nan), 0

    poses = [
        np.array([[p.x, p.y, p.z, p.visibility] for p in landmarks])
        for landmarks in result.pose_landmarks
    ]
    best = max(range(len(poses)), key=lambda i: np.prod(np.ptp(poses[i][:, :2], axis=0)))
    world = _points(result.pose_world_landmarks[best])
    return poses[best], world, count_people(poses)


def count_people(poses: list[np.ndarray]) -> int:
    """Count poses, ignoring the same person detected twice."""
    distinct: list[np.ndarray] = []
    for pose in poses:
        shoulders = pose[list(SHOULDERS), :2]
        width = np.linalg.norm(shoulders[0] - shoulders[1])
        centre = shoulders.mean(axis=0)
        if all(np.linalg.norm(centre - other) > max(width, 0.05) for other in distinct):
            distinct.append(centre)
    return len(distinct)


def assign_hands(pose: np.ndarray, found: list[np.ndarray], aspect: float) -> np.ndarray:
    """Match detected hands to the person's left and right wrists.

    MediaPipe's own left/right label depends on whether the image is mirrored, and it can't say
    whose hand it is. Matching by distance to the body's wrists answers both.
    """
    hands = np.full((2, 21, 3), np.nan)
    if np.isnan(pose[0, 0]) or not found:
        return hands

    scale = np.array([aspect, 1.0])
    shoulders = pose[list(SHOULDERS), :2] * scale
    reach = max(np.linalg.norm(shoulders[0] - shoulders[1]), 0.1)
    pairs = sorted(
        (np.linalg.norm((hand[0, :2] - pose[WRISTS[side], :2]) * scale), side, index)
        for side in (LEFT, RIGHT)
        for index, hand in enumerate(found)
    )
    used_sides, used_hands = set(), set()
    for distance, side, index in pairs:
        if distance > reach or side in used_sides or index in used_hands:
            continue
        hands[side] = found[index]
        used_sides.add(side)
        used_hands.add(index)
    return hands
