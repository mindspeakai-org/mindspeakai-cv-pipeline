"""Find faces and tell whose they are."""

from dataclasses import dataclass

import cv2
import numpy as np

from .models import ensure_model

MIN_SCORE = 0.8
MIN_WIDTH = 60  # pixels; smaller faces are too vague to learn from. `room` compares smaller ones
MIN_LOOK = 24  # pixels; a box smaller than this is too small to hold a face worth finding
MATCH = 0.4  # cosine similarity; see the README for how it was chosen
MARGIN = 0.05  # how much better the best match must be than the next person
BEST_OF = 3
MIN_ENROLMENT = 4
SAME_PERSON = 0.7  # least share of the photos that must be of one person
VIEWS = ("front", "left", "right")
TURNED = 0.12  # nose off the middle of the eyes, of the face's width: turned to a side


class FaceError(Exception):
    """Enrolment can't go ahead. The message says what to do about it."""


@dataclass
class Face:
    box: np.ndarray  # x, y, width, height in pixels
    raw: np.ndarray  # the detector's output, needed to line the face up

    @property
    def width(self) -> float:
        return float(self.box[2])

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

    def find(self, bgr: np.ndarray, least: float = MIN_WIDTH) -> list[Face]:
        """Faces at least `least` pixels wide."""
        height, width = bgr.shape[:2]
        self._detector.setInputSize((width, height))
        _, rows = self._detector.detect(bgr)
        faces = [Face(row[:4], row) for row in (rows if rows is not None else [])]
        return [face for face in faces if face.width >= least]

    def find_in(self, bgr: np.ndarray, box: tuple, least: float) -> list[Face]:
        """Faces inside a box, placed in the whole picture: quicker than searching all of it."""
        height, width = bgr.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(width, int(box[2]) + 1), min(height, int(box[3]) + 1)
        if x2 - x1 < MIN_LOOK or y2 - y1 < MIN_LOOK:
            return []
        faces = self.find(np.ascontiguousarray(bgr[y1:y2, x1:x2]), least)
        for face in faces:
            face.raw = face.raw.copy()  # x and y: the box's corner, then five points of the face
            face.raw[[0, 4, 6, 8, 10, 12]] += x1
            face.raw[[1, 5, 7, 9, 11, 13]] += y1
            face.box = face.raw[:4]
        return faces

    def face_in(self, bgr: np.ndarray, box: tuple) -> float:
        """The score of the clearest face inside a box, or 0: whether someone's face is there,
        however small, not whose it is."""
        height, width = bgr.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(width, int(box[2])), min(height, int(box[3]))
        if x2 - x1 < MIN_LOOK or y2 - y1 < MIN_LOOK:
            return 0.0
        self._detector.setInputSize((x2 - x1, y2 - y1))
        _, rows = self._detector.detect(np.ascontiguousarray(bgr[y1:y2, x1:x2]))
        return float(max((row[-1] for row in rows), default=0.0)) if rows is not None else 0.0

    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        """128 numbers describing the face, with length 1."""
        feature = self._embedder.feature(self._embedder.alignCrop(bgr, face.raw)).ravel()
        return (feature / np.linalg.norm(feature)).astype(np.float32)

    def enrol(self, images: list[np.ndarray]) -> tuple[np.ndarray, list[str]]:
        """One person's embeddings from several images, (faces, 128), and which view each is of.

        A face that most of the others don't match, turned too far or badly lit, is left out.
        """
        found, views = [], []
        for image in images:
            faces = self.find(image)
            if len(faces) > 1:
                raise FaceError("More than one face is in view. Only one person should be")
            if faces:
                found.append(self.embed(image, faces[0]))
                views.append(facing(faces[0]))
        if len(found) < MIN_ENROLMENT:
            raise FaceError(
                "The face wasn't clear enough. Move closer, face a light, and try again"
            )
        embeddings = np.array(found)
        agree = (embeddings @ embeddings.T >= MATCH).sum(axis=1) - 1  # each matches itself
        good = agree > (len(found) - 1) / 2
        if good.sum() < max(MIN_ENROLMENT, SAME_PERSON * len(found)):
            raise FaceError("The images don't all look like the same person. Try again")
        return embeddings[good], [view for view, kept in zip(views, good, strict=True) if kept]


def facing(face: Face) -> str:
    """Which way a face is turned, by where the nose is between the eyes: one of VIEWS.

    `left` is towards their own left, which is to the right in a picture that isn't mirrored.
    """
    right_eye, left_eye, nose = face.raw[4:10:2]  # x of each
    turned = (nose - (right_eye + left_eye) / 2) / face.width
    return "front" if abs(turned) < TURNED else "left" if turned > 0 else "right"


def similarity(embedding: np.ndarray, known: np.ndarray) -> float:
    """How alike a face is to someone's enrolled images, from -1 to 1."""
    return float(np.sort(known @ embedding)[-BEST_OF:].mean())


def identify(embedding: np.ndarray, gallery: dict[int, np.ndarray]) -> int | None:
    """The enrolled person this is, or None for a stranger or a close call between two people."""
    return match(embedding, gallery)[0]


def match(embedding: np.ndarray, gallery: dict[int, np.ndarray]) -> tuple[int | None, float]:
    """The enrolled person this is, as `identify`, and how alike the face is to the most alike."""
    ranked = sorted(
        ((similarity(embedding, known), person) for person, known in gallery.items()), reverse=True
    )
    if not ranked:
        return None, -1.0
    best, person = ranked[0]
    close = len(ranked) > 1 and best - ranked[1][0] < MARGIN
    return (None if best < MATCH or close else person), best


def average(embeddings: list[np.ndarray]) -> np.ndarray:
    """Several looks at one face as one, which says more than any of them (PHASE_9B.md)."""
    mean = np.mean(embeddings, axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-9)
