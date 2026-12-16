"""Find faces and tell whose they are."""

from dataclasses import dataclass

import cv2
import numpy as np

from .models import ensure_model

MIN_SCORE = 0.8
MIN_WIDTH = 60  # pixels; smaller faces are too vague to compare
MATCH = 0.4  # cosine similarity; see the README for how it was chosen
MARGIN = 0.05  # how much better the best match must be than the next person
BEST_OF = 3
MIN_ENROLMENT = 4


class FaceError(Exception):
    """Enrolment can't go ahead. The message says what to do about it."""


@dataclass
class Face:
    box: np.ndarray  # x, y, width, height in pixels
    raw: np.ndarray  # the detector's output, needed to line the face up

    def contains(self, point: np.ndarray) -> bool:
        x, y, width, height = self.box
        return bool(x <= point[0] <= x + width and y <= point[1] <= y + height)


class FaceReader:
    """Not safe to share between threads."""

    def __init__(self):
        self._detector = cv2.FaceDetectorYN.create(
            str(ensure_model("face_detector")), "", (320, 320), MIN_SCORE
        )
        self._embedder = cv2.FaceRecognizerSF.create(str(ensure_model("face_embedder")), "")

    def find(self, bgr: np.ndarray) -> list[Face]:
        """Faces large enough to compare."""
        height, width = bgr.shape[:2]
        self._detector.setInputSize((width, height))
        _, rows = self._detector.detect(bgr)
        faces = [Face(row[:4], row) for row in (rows if rows is not None else [])]
        return [face for face in faces if face.box[2] >= MIN_WIDTH]

    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        """128 numbers describing the face, with length 1."""
        feature = self._embedder.feature(self._embedder.alignCrop(bgr, face.raw)).ravel()
        return (feature / np.linalg.norm(feature)).astype(np.float32)

    def enrol(self, images: list[np.ndarray]) -> np.ndarray:
        """Embeddings for one person from several images: (images, 128)."""
        found = []
        for image in images:
            faces = self.find(image)
            if len(faces) > 1:
                raise FaceError("More than one face is in view. Only one person should be")
            if faces:
                found.append(self.embed(image, faces[0]))
        if len(found) < MIN_ENROLMENT:
            raise FaceError(
                "The face wasn't clear enough. Move closer, face a light, and try again"
            )
        embeddings = np.array(found)
        if np.median(embeddings @ embeddings.T, axis=1).min() < MATCH:
            raise FaceError("The images don't all look like the same person. Try again")
        return embeddings


def similarity(embedding: np.ndarray, known: np.ndarray) -> float:
    """How alike a face is to someone's enrolled images, from -1 to 1."""
    return float(np.sort(known @ embedding)[-BEST_OF:].mean())


def identify(embedding: np.ndarray, gallery: dict[int, np.ndarray]) -> int | None:
    """The enrolled person this is, or None for a stranger or a close call between two people."""
    ranked = sorted(
        ((similarity(embedding, known), person) for person, known in gallery.items()), reverse=True
    )
    if not ranked or ranked[0][0] < MATCH:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < MARGIN:
        return None
    return ranked[0][1]
