"""What the people in one camera's view are doing, over one monitoring session.

`Room` reads each frame's observation (and the frame itself, for poses and faces) and keeps, for
every person it follows:

- a **track**: the same box from frame to frame (`tracking`). Its number means nothing beyond
  this camera and session, and never who someone is. A track counts as a person only once it is
  verified: it moved, the picture inside its box changed, or it was detected confidently from
  the start. Coats on a door can score as people for minutes, and the pose model finds a body in
  them, but they neither move nor change. Until then a track is a `candidate`: followed like
  anyone else, with poses and postures, but shown apart, not counted, and its records are held
  back. Once verified, they are released, so no time is lost; if it ends first, they are dropped.
  A candidate not verified within CANDIDATE_SECONDS is taken for a thing: its records are dropped
  and only what could still verify it is kept, so a coat watched for hours costs nothing. If a
  thing does move or change, it is followed from then on.
- a **segment**: a stretch of a track believed to be one person throughout. A segment ends
  whenever that belief weakens: people overlapping (`crowded`), someone vanishing beside others
  or appearing beside them, being out of sight for long, moving while the camera was off, or
  several faces of someone else.
  Identity belongs to a segment, never to a track, so a tracking mistake can't hand one person's
  history to another. Time spent overlapping goes to a segment that faces never name.
- a **posture** and how long it has lasted (`posture`), kept as intervals of time.
- if asked to (`interactions`), what they are **doing** with the things around them: actions,
  kept as intervals beside the posture, never instead of it, and the things themselves.

and for the room: occupied, empty, uncertain, paused or unavailable, and since when.

Everything is timed by the frames' own times, never by counting frames. Gaps in coverage (a
pause, a lost camera, or no frames for MAX_FRAME_GAP seconds) count towards no posture:
intervals end at the last frame before a gap and begin again with the first one after it.

Each call returns an `Update`: what to show now (`view`), what happened (`events`) and the
records that make up the history (`records`). Records carry ids made here and are complete each
time, so storing one twice changes nothing. Nothing here stores anything, or knows names.
"""

import time
import uuid
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import appearance
from .faces import MATCH, FaceReader, average, match, similarity
from .interactions import Doing, Interactions, Note, Seen
from .kinds import TRACKED
from .pose import Pose, PoseEstimator
from .scene_cut import SceneCutDetector
from .posture import (
    LEARNED,
    LEGS,
    LYING,
    NO_POSE,
    SEATS,
    SITTING,
    STANDING,
    STEADY_MOVE,
    UNKNOWN,
    WALKING,
    Movement,
    PostureFilter,
    Reading,
    combine,
    read,
    steady,
)
from .posture_model import PostureModel
from .posture_model import reading as learned_reading
from .scene import Detection, Observation, overlap
from .tracking import CONFIRMED, LOST, LOST_SECONDS, TENTATIVE, Track, Tracker

# The room's states.
OCCUPIED, EMPTY, UNCERTAIN, UNAVAILABLE, PAUSED = (
    "occupied", "empty", "uncertain", "unavailable", "paused"
)  # fmt: skip
ROOM_STATES = (OCCUPIED, EMPTY, UNCERTAIN, UNAVAILABLE, PAUSED)
# A segment's identity.
UNIDENTIFIED = "unidentified"  # not enough evidence yet
RECOGNISED = "recognised"  # by their face, several times over
ASSIGNED = "assigned"  # by the owner
CLEARED = "cleared"  # the owner said it is nobody in particular
STRANGER = "unknown"  # a face seen often enough that matches nobody enrolled
AMBIGUOUS = "ambiguous"  # faces of two people, or of someone already in view
SUSPENDED = "suspended"  # overlapping someone else: faces aren't trusted
FACE, MANUAL = "face", "manual"

MAX_FRAME_GAP = 3.0  # seconds without a frame that count as a gap in coverage
KEEP_GAP = 30.0  # after a gap up to this long, people may be found again where they were
MOVED_IN_GAP = 0.5  # IoU with the box before a gap under which someone moved: a new segment
ABSENT_KEEP = 2.0  # seconds missing that are bridged; after that the posture starts afresh
HIDDEN_GRACE = 0.5  # vanishing beside others for longer makes everyone involved uncertain
BESIDE = 0.25  # share of the smaller box two people's boxes share when beside each other
# IoU with someone else that starts and ends crowding. The detector merges person boxes that
# overlap more than 0.45, so two people overlapping this much are about to become one box.
CROWDED, UNCROWDED = 0.35, 0.2
CHECKPOINT = 10.0  # seconds between saving what is still going on
# Poses: often while a posture is changing or someone moves, less often when settled.
POSE_FAST, POSE_SLOW = 0.2, 0.5
# Extra-quiet settled interval when adaptive pose scheduling is active (None/0 = disabled)
POSE_STABLE = 0.0
# The learned model for poses the rules can't read (posture_model), trained on development
# footage (PHASE_9A_1.md); None: the rules alone
POSTURE_MODEL: str | None = str(Path(__file__).parent / "data" / "posture_model.json")
POSES_PER_FRAME = 2
RESHAPED = 0.15  # a box whose height changed by this share since the last pose gets one now
STALE_POSE = 2.0  # seconds after which a pose says nothing about the posture
# Seconds a candidate has to show it is a person, counted from when first seen if it does. After
# that it is taken for a thing: still shown, but with no history, poses or effect on the room.
CANDIDATE_SECONDS = 10.0
# Verification, measured on GMDCSA24 subjects 1 and 2 and the stage 2 clips (PHASE_9A.md): coats
# are detected at 0.58 to 0.71 on average and change by at most 0.39; people who neither move
# nor change are detected at 0.83 or more. Detected at 0.8 for 0.4 s showed real people after
# 0.5 s on average and let 4 of 49 false tracks through, against 1.1 s and 5 for 0.75 over 1 s.
VERIFY_MOVE = 0.3  # box moved this far, in heights of its first box
VERIFY_RESHAPE = 0.25  # or its height changed by this share
VERIFY_HELD = 0.3  # seconds, and stayed changed: boxes on clothes flicker between sizes
VERIFY_CHANGE = 0.4  # or its picture changed this much (mean difference, normalised grey)
VERIFY_CONFIDENCE = 0.8  # or it was detected this confidently on average,
VERIFY_SECONDS = 0.4  # for this long since first seen
VERIFY_FACE = 0.5  # seconds between looks for a face in an unverified box (a face verifies it)
LOOK_SIZE = (12, 24)  # the picture inside a box, compared at this size
LOOK_OVERLAP = 0.1  # share of a box covered by another before its picture says nothing
# Pictures are compared only in about the same box: one that jumps between sizes (as boxes on
# clothes do) would compare two different parts of the scene, which always differ
LOOK_SAME = 0.7  # overlap (IoU) with the box first measured
AGREEMENT = 2.0  # seconds of readings that a posture's confidence is measured over
# Faces: often until someone is named, then now and then, to notice a mistake. Measured on GMDCSA24
# subjects 1 and 2 and 13 clips of other people, in pictures 1280 pixels wide (PHASE_9B.md).
FACE_LOOK, FACE_CHECK = 0.5, 2.0
FACE_LEAST = 24  # pixels wide: about 5 metres away. Smaller ones match less, but no more wrongly
FACE_CLEAR = 36  # pixels wide: only from here does an unfamiliar face count towards a stranger
KNOWN_VOTES = 3  # looks needed before a face names someone: all of them, or taken together
RIVAL_VOTES = 2  # looks at anyone else that make it ambiguous instead
STRANGER_VOTES = 3
UNLIKE = 0.3  # less alike than this to everyone, a face is a stranger's; up to MATCH, unsure
LOOKS_KEPT = 10  # the latest looks at a face, taken together; in memory only, while followed
SURE = 0.6  # as alike as a face gets to itself on another day: full confidence
# Clothing, for a name lost when people cross: it says who someone probably is until a face does.
WEAR_LOOK = 0.2  # seconds between looks at what someone wears, while nobody overlaps them
WEAR_LOOKS = 3  # looks at it before it is compared
LIKELY_WITHIN = 15.0  # seconds since we last knew who they were
LIKELY_FOR = 120.0  # seconds it is believed without a face
# Least likeness of the clothes, and by how much it must beat every alternative. Where the box was
# followed all along, movement speaks for them too. Someone who appears elsewhere has only their
# clothes to go by: at 0.75, 41% of 116 pairs of different people pass, at 0.93 none (PHASE_9B.md).
ALIKE, CLEARLY = 0.93, 0.1
ALIKE_SAME_TRACK, CLEARLY_SAME_TRACK = 0.75, 0.04
SWITCH_VOTES, SWITCH_WINDOW = 3, 6  # looks at someone else, of the last few, that end a segment
MAX_VOTES = 30
HEAD = 0.6  # a face must be in this top share of the person's box, unless they lie down
# Doorway (experimental).
DOORWAY_OVERLAP = 0.25  # of the smaller of person and doorway
INSIDE_ROOM = 0.1  # overlap with the doorway under which someone is in the room
ENTRY_SECONDS = 15.0  # to walk from the doorway into the room for it to count as arriving
ALREADY_THERE = 0.5  # seconds: people seen this soon after coverage starts were in the room
# Following the camera: the share of the picture that must be background, not people, to measure
# how far it moved; how many background corners must be followed, and what share of them must
# agree; and the width, in pixels, of the grey copy it is measured on. Otherwise, or if it moved
# less than a pixel of the frame, the camera is taken to have stayed still.
BACKGROUND = 0.25
CAMERA_CORNERS = 10
CAMERA_AGREE = 0.5
CAMERA_WIDTH = 320


def _id() -> str:
    return uuid.uuid4().hex


@dataclass
class Segment:
    id: str
    session_id: str
    track_id: int
    started_at: int  # ms, in the frames' times
    ended_at: int | None = None
    reliable: bool = True
    person_id: int | None = None
    source: str | None = None  # FACE or MANUAL
    status: str = UNIDENTIFIED
    ended_by: str | None = None


@dataclass
class Interval:
    """One posture held during one segment, from `started_at` to `ended_at` in ms."""

    id: str
    segment_id: str
    posture: str
    started_at: int
    ended_at: int


@dataclass
class RoomInterval:
    """The room's state from `started_at` to `ended_at`. Paused and unavailable are gaps."""

    id: str
    session_id: str
    state: str
    started_at: int
    ended_at: int


@dataclass
class Event:
    id: str
    session_id: str
    kind: str
    at: int  # ms
    track_id: int | None = None
    segment_id: str | None = None
    person_id: int | None = None  # for identity events: who the segment became
    previous_person_id: int | None = None  # and who it was before
    detail: dict = field(default_factory=dict)  # never names or faces

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Action:
    """Something someone did during one segment, from `started_at` to `ended_at` in ms."""

    id: str
    session_id: str
    segment_id: str
    track_id: int
    kind: str  # one of interactions.ACTIONS
    started_at: int
    ended_at: int
    object: str | None = None  # the thing it was done with: an id within the session,
    category: str | None = None  # and its kind
    hand: str | None = None  # "left", "right" or "both"
    quality: str = ""  # how complete the signs of it were
    signs: list = field(default_factory=list)  # [what, seen]: True, False or None, not checkable
    # The paths that told of it, joined by "+": "rules" over things, "movement", "video"
    source: str = "rules"


Record = Segment | Interval | RoomInterval | Event | Action


@dataclass
class Update:
    records: list[Record] = field(default_factory=list)  # to store, in this order
    events: list[Event] = field(default_factory=list)
    view: dict | None = None  # after a frame: what is in the room now


@dataclass(frozen=True)
class Doorway:
    """A doorway's box, as fractions of the picture's width and height. Experimental."""

    box: tuple[float, float, float, float]


@dataclass(eq=False)
class Evidence:
    """What shows a track to be a person: its box moving or holding a new shape, the picture in
    it changing, steady confident detection, or a face in it. None needs the person to move."""

    first_box: tuple
    look: np.ndarray | None = None  # the picture in the box when first measured
    look_camera: tuple[float, float] = (0.0, 0.0)  # where the camera was then
    look_box: tuple = ()  # and the box
    confidence: tuple[float, int] = (0.0, 0)  # detection confidences: sum, frames
    face_due: float = 0.0  # watched time of the next look for a face
    reshaped: float | None = None  # watched time since when the height has been changed
    verified_by: str | None = None  # "moved", "changed", "detected" or "face"; None until then


@dataclass(eq=False)
class Parted:
    """Someone lost in a crossing or out of sight a moment ago, and what they wore."""

    person_id: int | None
    wearing: np.ndarray
    known_at: float  # watched time when it was last known who they were
    track_id: int
    seen_at: float  # watched time when they were last seen
    began: int  # ms: when the segment they were lost from began,
    ended: int  # and when they were last seen in it


@dataclass(eq=False)
class Person:
    """A confirmed track and everything known about it."""

    track: Track
    segment: Segment
    posture: PostureFilter
    interval: Interval | None = None  # the posture interval going on, while being seen
    last_seen: int = 0  # ms, when last observed
    was_observed: bool = True
    movement: Movement = field(default_factory=Movement)
    pose: Pose | None = None
    reading: Reading = Reading(UNKNOWN, NO_POSE)  # posture from the latest pose
    # Lately: (watched time, posture read with movement, evidence), for confidence
    readings: deque = field(default_factory=deque)
    pose_at: float = -1.0  # watched time of the latest pose
    pose_due: float = 0.0
    pose_height: float = 0.0  # box height at the latest pose
    stood: tuple | None = None  # the box where a pose last showed them standing, on their legs
    anchor: tuple | None = None  # the box when the posture was last seen in a pose
    face_due: float = 0.0
    votes: list[tuple[int, int | str]] = field(default_factory=list)  # (ms, person or STRANGER)
    looks: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (ms, face measured)
    returned: int | None = None  # ms, back after an absence, until faces show who it is
    wearing: np.ndarray | None = None  # the colours of their clothes in this segment
    wear_looks: int = 0
    wear_due: float = 0.0
    # Who they probably are, by their clothes, until a face says: person, likeness, when last known
    likely: tuple[int, float, float] | None = None
    not_likely: bool = False  # their face said otherwise in this segment
    observed_ms: int = 0  # posture intervals ended so far on this track
    crowded: bool = False
    beside: set[int] = field(default_factory=set)  # tracks beside them when last seen
    hidden: tuple[int, float, set[int]] | None = None  # vanished beside others: ms, clock, who
    gap_box: tuple | None = None  # where they were when coverage stopped
    last_box: tuple | None = None  # where they were when last seen
    from_doorway: bool = False
    been_in_room: bool = False
    evidence: Evidence | None = None  # set when followed

    @property
    def verified(self) -> bool:
        return self.evidence.verified_by is not None


class Room:
    """One camera, one monitoring session. Not safe to share between threads."""

    def __init__(
        self,
        session_id: str,
        pose: PoseEstimator | None = None,
        faces: FaceReader | None = None,
        gallery=dict,
        doorway: Doorway | None = None,
        model: PostureModel | None = None,
        interactions: Interactions | None = None,
        scene_cut: bool = False,
    ):
        """`gallery()` gives everyone's enrolled faces, and is asked again before each look.
        `model` reads the poses the rules can't; without it, the one in POSTURE_MODEL does.

        Without `pose` there are no postures but walking; without `faces` nobody is recognised.
        With `interactions`, things are followed as well, and what people do with them and
        without.
        """
        self.session_id = session_id
        self.doorway = doorway
        self._pose = pose
        self._faces = faces
        self._gallery = gallery
        self._tracker = Tracker()
        self._model = model or (PostureModel.load(POSTURE_MODEL) if POSTURE_MODEL else None)
        self.people: dict[int, Person] = {}  # by track number, candidates included
        # Records of candidates, by track number, then by record id (saving again replaces)
        self._held: dict[int, dict[str, Record]] = {}
        self._held_segments: dict[str, int] = {}  # their segments' track numbers
        # Candidates taken for things, by track number: only what could still verify them
        self._things: dict[int, tuple[Track, Evidence]] = {}
        self._left = 0  # people followed and gone, this session
        self._last_ms: int | None = None  # the latest frame's time
        self._clock = 0.0  # seconds watched: frame time without the gaps
        self._offset = 0.0  # frame time minus watched time, in this stretch of coverage
        self._covering = False
        self._gap_since = 0
        self._stretch_ms = 0  # frame time when coverage last began
        self._stretch_clock = 0.0
        self._covered_ms = 0  # in stretches that have ended
        self._gaps = 0
        self._room: RoomInterval | None = None
        self._occupied_since: int | None = None
        self._last_person_ms: int | None = None
        self._announced: str | None = None  # of OCCUPIED and EMPTY, the last one announced
        self._recently_left: list[tuple[float, tuple]] = []  # watched time and last box
        self._next_checkpoint = 0
        self._saved: set[str] = set()  # intervals saved while going on, not yet ended
        self._size = (0, 0)  # the frame's width and height
        self._small: np.ndarray | None = None  # the last frame, small and grey
        self._small_people: list[tuple] = []  # their boxes in it
        self._camera = np.zeros(2)  # how far the picture has moved, in pixels, while watching
        self._camera_moved_last = False
        self._recognition = "off" if faces is None else "on"
        self._was: dict[int, int] = {}  # person: when an ended segment of theirs ended, latest
        self._parted: list[Parted] = []
        self._interactions = interactions
        self._cut_detector = SceneCutDetector() if scene_cut else None
        self._out = Update()

    def scheduler_hints(self) -> dict:
        """Signals for DetectorScheduler so it forces fresh detection on uncertainty or motion."""
        followed = [p for p in self.people.values() if p.track.state == CONFIRMED]
        confs = [p.track.confidence for p in followed if p.track.confidence is not None]
        speeds = [s for p in followed if (s := p.movement.speed()) is not None]
        return {
            "tracked_boxes": [p.track.box for p in self.people.values()],
            "tentative": sum(1 for t in self._tracker.tracks if t.state == TENTATIVE),
            "lost": sum(1 for t in self._tracker.tracks if t.state == LOST),
            "crowded": any(p.crowded for p in self.people.values()),
            "unverified": sum(1 for p in self.people.values() if not p.verified),
            "min_confidence": min(confs) if confs else None,
            "max_speed": max(speeds) if speeds else None,
            "camera_moved": self._camera_moved_last,
        }

    # What the caller tells it

    def observe(
        self,
        observation: Observation,
        image: np.ndarray,
        skeleton: bool = False,
        paths: bool = False,
        inspect: bool = False,
    ) -> Update:
        """Take in one analysed frame. Frames must come in time order. With `skeleton` the view
        has everyone's body points, with `paths` what each way of recognising made of them, and
        with `inspect` what became of every object detected."""
        self._out = Update()
        now = observation.timestamp_ms
        if self._last_ms is not None:
            now = max(now, self._last_ms)
            if self._covering and now - self._last_ms > MAX_FRAME_GAP * 1000:
                self._stop(UNAVAILABLE, "no_frames")
        if not self._covering:
            self._resume(now)
        self._last_ms = now
        self._clock = now / 1000 - self._offset
        self._size = (observation.frame_width, observation.frame_height)

        timings = {
            "detector_ran": observation.detector_ran,
            "detector_reason": observation.detector_reason,
            "detector_age_ms": observation.detector_age_ms,
            "predicted_only": not observation.detector_ran,
            "scene_cut": False,
        }
        if self._cut_detector is not None:
            cut = self._cut_detector.observe(image, self._clock)
            timings["scene_cuts"] = self._cut_detector.cuts
            if cut.is_cut:
                timings["scene_cut"] = True
                for person in list(self.people.values()):
                    self._leave(person, "scene_cut")
                self._tracker.end_all()
                self._things.clear()
                self._small = None
                self._small_people = []
                self._camera = np.zeros(2)
                self._camera_moved_last = False
                if self._interactions is not None:
                    self._interactions.interrupt(forget=True)
                    self._keep_actions(self._interactions.take_ended())
                self._event(
                    "scene_cut",
                    now,
                    detail={
                        "hist_dist": round(cut.hist_dist, 3),
                        "struct_dist": round(cut.struct_dist, 3),
                        "score": round(cut.score, 3),
                    },
                )
        start = time.perf_counter()
        if observation.detector_ran:
            self._follow_camera(
                image, [d.bbox for d in observation.people + observation.weak_people]
            )
            ended = self._tracker.update(self._clock, observation.people, observation.weak_people)
            for track in ended:
                self._things.pop(track.track_id, None)
                if track.track_id in self.people:
                    self._leave(self.people[track.track_id], "left_view")
            self._welcome()
            self._verify(image)
            self._release()
            self._follow(now)
        else:
            # Scheduled detector skip: advance Kalman prediction only.
            # Never verify candidates, extend confirmed history last_seen, or treat predicted
            # boxes as fresh observations.
            self._follow_camera(image, [p.track.box for p in self.people.values()])
            ended = self._tracker.predict_only(self._clock)
            for track in ended:
                self._things.pop(track.track_id, None)
                if track.track_id in self.people:
                    self._leave(self.people[track.track_id], "left_view")
        timings["tracking_ms"] = _since(start)

        start = time.perf_counter()
        timings["poses"] = self._postures(observation.objects, image)
        timings["pose_ms"] = _since(start)
        start = time.perf_counter()
        timings["faces"] = self._recognise(image, now)
        self._compare_clothes(image)
        timings["face_ms"] = _since(start)
        if self._interactions is not None:
            start = time.perf_counter()
            self._interact(observation, image)
            timings["hands"] = self._interactions.hands_read
            timings["closer_looks"] = self._interactions.looks
            timings["interaction_ms"] = _since(start)
            timings |= self._interactions.costs  # of that, and the video model's own beside it

        self._occupancy(now)
        self._checkpoint(now)
        self._out.view = self._view(observation, skeleton, paths, timings)
        if self._interactions is not None and self._interactions.paths.objects:
            # Of the kinds that are followed, only what is believed to be there is to be shown
            self._out.view["others"] = [
                i for i, thing in enumerate(observation.objects) if thing.label not in TRACKED
            ]
        if inspect and self._interactions is not None:
            self._out.view["inspection"] = self._inspection(observation)
        return self._out

    def camera(self, status: str) -> Update:
        """The camera was paused or lost ("paused", "disconnected"), or is back ("active")."""
        self._out = Update()
        state = {"paused": PAUSED, "disconnected": UNAVAILABLE}.get(status)
        if state is None or self._last_ms is None:
            return self._out
        if self._covering:
            self._stop(state, status)
        elif self._room.state != state:
            self._set_room(state, self._room.started_at)
        return self._out

    def assign(self, segment_id: str, person_id: int | None) -> Update | None:
        """The owner says who someone being followed is, or (None) that it is nobody they know.

        Returns None if that segment has ended: its history is then the caller's to change.
        Anyone else in view who had been given that person loses them.
        """
        person = next((p for p in self._persons() if p.segment.id == segment_id), None)
        if person is None:
            return None
        self._out = Update()
        at = self._last_ms
        if person_id is not None:
            for other in self.people.values():
                if other is not person and other.segment.person_id == person_id:
                    other.segment.person_id, other.segment.source = None, None
                    other.segment.status = UNIDENTIFIED if other.segment.reliable else SUSPENDED
                    other.votes.clear()
                    other.looks.clear()
                    self._emit(other.segment)
                    self._event("identity_cleared", at, other, previous=person_id)
        segment = person.segment
        before = segment.person_id
        person.likely = None
        segment.person_id, segment.source = person_id, MANUAL
        segment.status = ASSIGNED if person_id is not None else CLEARED
        self._emit(segment)
        if person_id is None:
            kind = "identity_cleared"
        else:
            kind = "identity_assigned" if before is None else "identity_corrected"
        self._event(kind, at, person, person_id, before)
        return self._out

    def forget_person(self, person_id: int) -> Update:
        """Someone was deleted: anyone in view who was them carries on as nobody in particular.

        Their segments are the caller's to delete. Nothing written from now on refers to them.
        """
        self._out = Update()
        self._was.pop(person_id, None)
        self._parted = [p for p in self._parted if p.person_id != person_id]
        for person in self.people.values():
            person.votes = [vote for vote in person.votes if vote[1] != person_id]
            person.looks.clear()  # they may be of the face deleted
            if person.likely is not None and person.likely[0] == person_id:
                person.likely = None
            if person.segment.person_id != person_id:
                continue
            at = max(self._last_ms, person.segment.started_at)
            person.segment = self._segment(person.track.track_id, at, person.segment.reliable)
            if self._interactions is not None:
                self._interactions.disown(person.track.track_id, person.segment.id)
            person.votes.clear()
            if person.interval is not None:
                posture = person.interval.posture
                person.interval = Interval(_id(), person.segment.id, posture, at, at)
        return self._out

    def close(self) -> Update:
        """The session is over, at its last frame."""
        self._out = Update()
        if self._last_ms is not None:
            if self._covering:
                self._stop(PAUSED, "stopped")
            for person in list(self.people.values()):
                self._leave(person, "stopped", announce=False)
            self._event("monitoring_stopped", self._last_ms)
        self._tracker.end_all()
        self._things.clear()
        return self._out

    def ended_as(self, person_id: int, ended_at: int) -> None:
        """A segment of this session that has ended was given to someone, by the caller.

        Faces then won't name anyone in view as them for a time that overlaps it.
        """
        self._was[person_id] = max(self._was.get(person_id, ended_at), ended_at)

    def live_segments(self) -> set[str]:
        return {person.segment.id for person in self._persons()}

    def ongoing(self) -> tuple[list[tuple[Interval, int | None]], RoomInterval | None]:
        """What is going on and saved only now and then, as far as it has got.

        The posture intervals going on, each with who its segment is, and the room's state.
        """
        intervals = [
            (replace(p.interval, ended_at=p.last_seen), p.segment.person_id)
            for p in self._persons()
            if p.interval is not None and p.last_seen > p.interval.started_at
        ]
        room = self._room
        if room is None or self._last_ms is None or self._last_ms <= room.started_at:
            return intervals, None
        return intervals, replace(room, ended_at=self._last_ms)

    @property
    def last_ms(self) -> int | None:
        return self._last_ms

    @property
    def occupancy(self) -> str | None:
        return self._room.state if self._room else None

    # Coverage

    def _stop(self, state: str, reason: str) -> None:
        """Coverage ends at the last frame: end every interval, and keep tracks for later."""
        at = self._last_ms
        self._covered_ms += at - self._stretch_ms
        for person in self.people.values():
            self._end_interval(person, person.last_seen)
            person.gap_box = person.track.box  # someone who vanished beside others still did
        if self._interactions is not None:
            self._interactions.interrupt()
            self._keep_actions(self._interactions.take_ended())
        self._tracker.interrupt()
        self._covering = False
        self._gap_since = at
        self._gaps += 1
        self._small = None
        self._set_room(state, at)
        self._event("coverage_ended", at, detail={"reason": reason})

    def _resume(self, now: int) -> None:
        if self._last_ms is None:
            self._offset = now / 1000
            self._event("monitoring_started", now)
        else:
            if now - self._gap_since > KEEP_GAP * 1000:
                for person in list(self.people.values()):
                    self._leave(person, "coverage")
                self._tracker.end_all()
                self._things.clear()
                if self._interactions is not None:
                    self._interactions.interrupt(forget=True)
            # Watched time carries on from where it stopped, as if one more frame had come.
            self._offset = now / 1000 - (self._clock + 0.1)
            self._event("coverage_started", now)
        self._covering = True
        self._stretch_ms = now
        self._stretch_clock = now / 1000 - self._offset
        self._next_checkpoint = now + int(CHECKPOINT * 1000)
        self._set_room(UNCERTAIN, now)

    def _real(self, clock: float) -> int:
        """Frame time in ms of a watched time, within this stretch of coverage."""
        return round((max(clock, self._stretch_clock) + self._offset) * 1000)

    def _follow_camera(self, image: np.ndarray, people: list) -> None:
        """Add up how far the whole picture moved since the last frame, if it clearly did.

        A moving camera makes everyone seem to move; this is taken away from their movement. It
        is measured on the background only: corners outside people, in this frame or the last,
        are followed from the last frame to this one, and the camera moved by the median, if
        most of them agree. Otherwise someone walking across a large part of the picture would
        seem to move the camera. (Phase correlation, used before Phase 9A.1, read a pan as about
        two thirds of what it was once people were masked out, and as almost nothing on a plain
        picture: the mask's edges, the same in both frames, pulled it towards no movement.)
        """
        height, width = image.shape[:2]
        scale = CAMERA_WIDTH / width
        size = (CAMERA_WIDTH, max(8, round(height * scale)))
        small = cv2.cvtColor(
            cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        boxes = [tuple(round(v * scale) for v in box) for box in people]
        self._camera_moved_last = False
        if self._small is not None and self._small.shape == small.shape:
            background = np.full(small.shape, 255, np.uint8)
            for x1, y1, x2, y2 in boxes + self._small_people:
                background[max(0, y1 - 2) : y2 + 2, max(0, x1 - 2) : x2 + 2] = 0
            if np.count_nonzero(background) >= BACKGROUND * background.size:
                moved = self._camera_moved(self._small, small, background)
                if moved is not None and np.hypot(*moved) >= scale:  # a pixel of the frame
                    self._camera += moved / scale
                    self._camera_moved_last = True
        self._small, self._small_people = small, boxes

    @staticmethod
    def _camera_moved(last: np.ndarray, now: np.ndarray, background: np.ndarray):
        """How far the background moved from one small grey frame to the next, or None."""
        corners = cv2.goodFeaturesToTrack(last, 150, 0.01, 6, mask=background)
        if corners is None or len(corners) < CAMERA_CORNERS:
            return None  # too plain to tell
        followed, found, _ = cv2.calcOpticalFlowPyrLK(last, now, corners, None, maxLevel=2)
        shifts = (followed - corners)[found.ravel() == 1].reshape(-1, 2)
        if len(shifts) < CAMERA_CORNERS:
            return None
        median = np.median(shifts, axis=0)
        agree = np.mean(np.hypot(*(shifts - median).T) < 1.0)
        return median if agree >= CAMERA_AGREE else None

    # People

    def _welcome(self) -> None:
        """Start following newly confirmed tracks, as candidates, from when they were first seen."""
        for track in self._tracker.tracks:
            if track.state != CONFIRMED or track.track_id in self.people:
                continue
            if track.track_id not in self._things:
                self._take(track, track.first_seen, Evidence(track.box))

    def _take(self, track: Track, since: float, evidence: Evidence) -> None:
        """Follow a track from `since`, a watched time. Until verified, its records are held."""
        if evidence.verified_by is None:
            self._held[track.track_id] = {}
        first = self._real(since)
        person = Person(
            track=track,
            segment=self._segment(track.track_id, first),
            posture=PostureFilter(since),
            last_seen=self._last_ms,
            evidence=evidence,
        )
        person.interval = Interval(_id(), person.segment.id, UNKNOWN, first, first)
        self.people[track.track_id] = person
        self._event("person_observed", first, person)
        # Someone appearing beside others may have been hidden in one of their boxes.
        for other in self.people.values():
            if other is person or not other.track.observed:
                continue
            if other.track.first_seen >= since:
                continue  # they came into view together
            if _share(other.track.box, track.box) >= BESIDE:
                self._split(other, first, "appeared_beside")
        self._check_arrival(person)

    def _verify(self, image: np.ndarray) -> None:
        """Whether candidates, and things, have shown they are people. Candidates that haven't
        within CANDIDATE_SECONDS become things; things that do are followed from now on."""
        seen = [t for t in self._tracker.tracks if t.observed]
        for person in list(self.people.values()):
            track = person.track
            if person.verified or not track.observed:
                continue
            self._weigh(person.evidence, track, image, seen)
            if not person.verified and self._clock - track.first_seen > CANDIDATE_SECONDS:
                self._leave(person, "not_a_person", announce=False)  # its records are dropped
                self._things[track.track_id] = (track, person.evidence)
        for track_id, (track, evidence) in list(self._things.items()):
            if track.observed and self._weigh(evidence, track, image, seen):
                del self._things[track_id]
                self._take(track, self._clock, evidence)

    def _weigh(self, evidence: Evidence, track: Track, image: np.ndarray, seen: list) -> bool:
        """Add this frame to the evidence. Returns whether the track is now shown to be a person."""
        total, frames = evidence.confidence
        evidence.confidence = (total + track.confidence, frames + 1)
        x1, y1, x2, y2 = evidence.first_box
        height = max(y2 - y1, 1.0)
        bx1, _, bx2, by2 = track.box
        moved = np.hypot((bx1 + bx2 - x1 - x2) / 2, by2 - y2) / height
        if abs((track.box[3] - track.box[1]) / height - 1) < VERIFY_RESHAPE:
            evidence.reshaped = None
        elif evidence.reshaped is None:
            evidence.reshaped = self._clock
        if moved >= VERIFY_MOVE or (
            evidence.reshaped is not None and self._clock - evidence.reshaped >= VERIFY_HELD
        ):
            evidence.verified_by = "moved"
        elif self._changed(evidence, track, image, seen):
            evidence.verified_by = "changed"
        elif (
            self._clock - track.first_seen >= VERIFY_SECONDS
            and evidence.confidence[0] >= VERIFY_CONFIDENCE * evidence.confidence[1]
        ):
            evidence.verified_by = "detected"
        elif self._faces is not None and VERIFY_FACE and self._clock >= evidence.face_due:
            evidence.face_due = self._clock + VERIFY_FACE
            if self._faces.face_in(image, track.box) > 0:  # still, perhaps asleep, but a face
                evidence.verified_by = "face"
        return evidence.verified_by is not None

    def _changed(self, evidence: Evidence, track: Track, image: np.ndarray, seen: list) -> bool:
        """Whether the picture in the box changed since first measured: a body moving in it.

        Measured only while no other box covers it, the box is about where it was first
        measured, and the camera has not moved; after the camera moves, it is measured afresh.
        """
        box = track.box
        if any(t is not track and _share(box, t.box) > LOOK_OVERLAP for t in seen):
            return False
        if evidence.look is not None and overlap(box, evidence.look_box) < LOOK_SAME:
            return False
        look = appearance.picture(image, box, LOOK_SIZE)
        if look is None:
            return False
        camera = tuple(self._camera)
        if evidence.look is None or np.hypot(*np.subtract(camera, evidence.look_camera)) > 2:
            evidence.look, evidence.look_camera, evidence.look_box = look, camera, box
            return False
        return float(np.abs(look - evidence.look).mean()) >= VERIFY_CHANGE

    def _release(self) -> None:
        """Candidates verified since the last frame count from now on, from when first seen."""
        for track_id in list(self._held):
            person = self.people.get(track_id)
            if person is None or not person.verified:
                continue
            for record in self._held.pop(track_id).values():
                self._out.records.append(record)
                if isinstance(record, Event):
                    self._out.events.append(record)
            self._held_segments = {s: t for s, t in self._held_segments.items() if t != track_id}

    def _persons(self) -> list[Person]:
        """Those shown to be people: everyone followed but the candidates."""
        return [p for p in self.people.values() if p.verified]

    def _follow(self, now: int) -> None:
        """Keep each segment honest about who it is: gaps, crowding, and people hiding others."""
        for person in self.people.values():
            track = person.track
            if not track.observed:
                if person.interval is not None and self._clock - track.last_seen > ABSENT_KEEP:
                    self._end_interval(person, person.last_seen)
                if person.was_observed:
                    # Beside them where they were last seen, or where they are thought to be now
                    beside = self._beside(person) | {
                        other.track.track_id
                        for other in self.people.values()
                        if other.track.track_id in person.beside and other.track.observed
                    }
                    if beside and person.gap_box is None:
                        person.hidden = (person.last_seen, track.last_seen, beside)
                person.was_observed = False
                continue

            moved = person.gap_box is not None and (
                overlap(_whole(person.gap_box), _whole(track.box)) < MOVED_IN_GAP
            )
            # Not just the time since the last frame, which on a slow computer can be long as well
            missed = not person.was_observed or person.gap_box is not None
            away = (now - person.last_seen) / 1000 if missed else 0.0
            if moved:  # whoever they were ends when last seen, before the gap
                self._split(person, person.last_seen, "moved_during_gap", resume=now)
            elif person.hidden is not None and (
                self._clock - person.hidden[1] > HIDDEN_GRACE
                # Back at once, but not where they vanished: the track may have moved to the
                # person they vanished beside
                or overlap(_whole(person.last_box), _whole(track.box)) < MOVED_IN_GAP
            ):
                self._split(person, now, "was_hidden")
            elif (
                # Out of sight, or not watched, for long. Someone who was sitting or lying and is
                # found there was only missed; anyone else may have left, and this be someone new.
                away > ABSENT_KEEP
                and not (
                    person.posture.state in (SITTING, LYING)
                    and overlap(_whole(person.last_box), _whole(track.box)) >= MOVED_IN_GAP
                )
            ):
                self._split(person, person.last_seen, "was_away", resume=now)
            elif away > HIDDEN_GRACE and person.segment.source == FACE:
                # Taken for the same person, but someone else can have come in their place
                person.returned, person.face_due = now, self._clock
            if person.interval is None:  # back after a gap or a long absence
                # Back in the place and shape of the posture they were last seen in, they keep
                # it, as they would have without the gap. The gap itself counts for nothing.
                kept = person.posture.state if steady(person.anchor, track.box) else UNKNOWN
                person.posture = PostureFilter(self._clock, kept)
                person.pose, person.pose_due = None, self._clock
                person.reading = Reading(UNKNOWN, NO_POSE)
                person.readings.clear()
                if kept == UNKNOWN:
                    person.anchor = None
                person.movement.clear()
                person.interval = Interval(_id(), person.segment.id, kept, now, now)
            person.gap_box, person.hidden, person.was_observed = None, None, True
            person.last_seen, person.last_box = now, track.box

            # Someone out of sight for a moment counts where they are thought to be: two people
            # merged into one box are still two people overlapping.
            most = max(
                (
                    overlap(_whole(track.box), _whole(other.track.box))
                    for other in self.people.values()
                    if other is not person
                ),
                default=0.0,
            )
            if not person.crowded and most >= CROWDED:
                person.crowded = True
                self._split(person, now, "crowded", reliable=False)
            elif person.crowded and most < UNCROWDED:
                person.crowded = False
                self._split(person, now, "separated")
            person.beside = self._beside(person)
            person.movement.add(self._clock, track.box, tuple(self._camera))
            self._check_entry(person)

        # Someone who vanished beside others and stayed away: those beside them are uncertain,
        # because a track may have moved from one person to the other.
        for person in self.people.values():
            if person.hidden is None or not person.hidden[2] or person.track.observed:
                continue
            at, clock, beside = person.hidden
            if self._clock - clock > HIDDEN_GRACE:
                for other in self.people.values():
                    if other.track.track_id in beside and other.track.observed:
                        self._split(other, at, "beside_hidden")
                person.hidden = (at, clock, set())

    def _beside(self, person: Person) -> set[int]:
        """The tracks in view whose boxes are beside this person's."""
        return {
            other.track.track_id
            for other in self.people.values()
            if other is not person
            and other.track.observed
            and _share(other.track.box, person.track.box) >= BESIDE
        }

    def _leave(self, person: Person, reason: str, announce: bool = True) -> None:
        self._part(person)
        if self._interactions is not None:
            self._interactions.leave(person.track.track_id, person.track.last_seen)
            self._keep_actions(self._interactions.take_ended())
        self._end_interval(person, person.last_seen)
        segment = person.segment
        segment.ended_at, segment.ended_by = max(person.last_seen, segment.started_at), reason
        self._emit(segment)
        if segment.person_id is not None:
            self.ended_as(segment.person_id, segment.ended_at)
        if announce:
            self._event("person_left", person.last_seen, person, detail={"reason": reason})
            if reason == "left_view":
                self._check_exit(person)
        del self.people[person.track.track_id]
        if self._held.pop(person.track.track_id, None) is not None:  # never shown to be a person
            track_id = person.track.track_id
            self._held_segments = {s: t for s, t in self._held_segments.items() if t != track_id}
        else:
            self._recently_left = [
                (clock, box)
                for clock, box in self._recently_left
                if self._clock - clock < ABSENT_KEEP
            ] + [(self._clock, person.last_box or person.track.box)]
            self._left += 1
        if self._pose is not None:
            self._pose.release((self.session_id, person.track.track_id))

    # Segments and intervals

    def _segment(self, track_id: int, at: int, reliable: bool = True) -> Segment:
        status = UNIDENTIFIED if reliable else SUSPENDED
        segment = Segment(_id(), self.session_id, track_id, at, reliable=reliable, status=status)
        if track_id in self._held:
            self._held_segments[segment.id] = track_id
        self._emit(segment)
        return segment

    def _split(
        self, person: Person, at: int, reason: str, reliable: bool = True, resume: int = 0
    ) -> None:
        """End the person's segment at `at` and begin another, there or, after a gap, at `resume`.

        The posture carries on.
        """
        old = person.segment
        reliable = reliable and not person.crowded  # faces never name time spent overlapping
        at = max(at, old.started_at)
        if person.interval is not None:
            at = max(at, person.interval.started_at)
        if at == old.started_at and old.person_id is None:  # nothing to end: start it afresh
            old.reliable, old.status = reliable, UNIDENTIFIED if reliable else SUSPENDED
            self._emit(old)
            return
        self._part(person)
        old.ended_at, old.ended_by = at, reason
        self._emit(old)
        if old.person_id is not None:
            self.ended_as(old.person_id, at)
        begin = max(at, resume)
        person.wearing, person.wear_looks = None, 0
        person.likely, person.not_likely = None, False
        person.segment = self._segment(person.track.track_id, begin, reliable)
        person.returned = None
        person.votes = [vote for vote in person.votes if vote[0] >= begin]
        person.looks = [look for look in person.looks if look[0] >= begin]
        if person.interval is not None:
            posture = person.interval.posture
            self._end_interval(person, at)
            person.interval = Interval(_id(), person.segment.id, posture, begin, begin)
        if old.person_id is not None:
            detail = {"reason": reason, "segment": old.id}
            self._event("identity_suspended", begin, person, None, old.person_id, detail)
        self._decide(person)

    def _end_interval(self, person: Person, at: int) -> None:
        interval, person.interval = person.interval, None
        if interval is None:
            return
        interval.ended_at = max(at, interval.started_at)
        if interval.ended_at > interval.started_at:
            person.observed_ms += interval.ended_at - interval.started_at
        self._end(interval)

    def _end(self, interval: Interval | RoomInterval) -> None:
        """Save an ended interval. One that lasted no time is kept out of the history, unless a
        copy was saved while it went on: that copy is corrected, or it would overlap the next."""
        if interval.ended_at > interval.started_at or interval.id in self._saved:
            self._emit(interval)
        self._saved.discard(interval.id)

    # Postures

    def _postures(self, objects: list[Detection], image: np.ndarray) -> int:
        """Read poses for those most overdue, then move everyone's posture on."""
        seen = [p for p in self.people.values() if p.track.observed]
        poses = 0
        if self._pose is not None:
            furniture = [o for o in objects if o.label in SEATS]
            for person in seen:
                if self._interactions is not None:
                    wanted = self._interactions.wants_pose(person.track.track_id)
                    if wanted is not None:  # hands move faster than postures change
                        person.pose_due = min(person.pose_due, person.pose_at + wanted)
                height = person.track.box[3] - person.track.box[1]
                if person.pose_height and abs(height / person.pose_height - 1) > RESHAPED:
                    person.pose_due = min(person.pose_due, self._clock)
            due = sorted((p for p in seen if p.pose_due <= self._clock), key=lambda p: p.pose_due)
            # Watching hands takes a pose in most frames: with several people they take turns
            for person in due[: 1 if self._interactions is not None else POSES_PER_FRAME]:
                box = person.track.box
                others = [p.track.box for p in seen if p is not person]
                key = (self.session_id, person.track.track_id)
                person.pose = self._pose.estimate(
                    image, key, box, round(self._clock * 1000), others
                )
                person.reading = read(person.pose, box, furniture, person.stood)
                person.pose_at, person.pose_height = self._clock, box[3] - box[1]
                if person.reading.posture == STANDING and person.reading.reason == LEGS:
                    person.stood = _stood(person.stood, box)
                if self._model is not None:
                    temporal = {
                        "speed_cam_comp": person.movement.speed() or 0.0,
                        "speed_prev_delta": 0.0,
                        "box_height_delta": (
                            (box[3] - box[1]) / max(person.pose_height, 1.0) - 1.0
                            if person.pose_height
                            else 0.0
                        ),
                        "box_top_delta": (
                            (box[1] - person.stood[1]) / max(person.stood[3] - person.stood[1], 1.0)
                            if person.stood is not None
                            else 0.0
                        ),
                        "box_y_variance": 0.0,
                        "torso_y_delta": 0.0,
                    }
                    person.reading = learned_reading(
                        self._model, person.pose, box, furniture, person.reading, temporal
                    )
                settled = not person.posture.settling and person.posture.state != WALKING
                very_stable = (
                    POSE_STABLE > 0
                    and settled
                    and person.verified
                    and person.posture.state != UNKNOWN
                    and steady(person.anchor, box)
                    and (person.movement.speed() or 0.0) < 0.06
                )
                interval = POSE_STABLE if very_stable else (POSE_SLOW if settled else POSE_FAST)
                person.pose_due = self._clock + interval
                poses += 1
        for person in seen:
            box = person.track.box
            fresh = person.pose_at == self._clock and person.pose is not None
            reading = person.reading
            guess = reading.posture if self._clock - person.pose_at <= STALE_POSE else UNKNOWN
            walking = person.posture.state == WALKING
            guess = combine(guess, person.movement.speed(), walking, box)
            if fresh or guess == WALKING:
                # Walking from a box alone, with no standing legs seen, rests on less
                evidence = reading.evidence if reading.posture in (guess, STANDING) else 0.3
                person.readings.append((self._clock, guess, evidence))
            while person.readings and self._clock - person.readings[0][0] > AGREEMENT:
                person.readings.popleft()
            before = person.posture.state
            if fresh and guess == before != UNKNOWN:
                person.anchor = box
            held = steady(person.anchor, box)
            changed = person.posture.update(self._clock, guess, fresh or guess == WALKING, held)
            if changed is None:
                continue
            person.anchor = box if person.posture.state not in (UNKNOWN, WALKING) else None
            at = max(self._real(changed), person.interval.started_at)
            self._end_interval(person, at)
            person.interval = Interval(_id(), person.segment.id, person.posture.state, at, at)
            if person.posture.state != UNKNOWN:
                detail = {"from": before, "to": person.posture.state}
                self._event("posture_changed", at, person, detail=detail)
        return poses

    # What people do with things

    def _interact(self, observation: Observation, image: np.ndarray) -> None:
        """Follow the things in view and what those shown to be people do with them."""
        people = [
            Seen(
                track_id=p.track.track_id,
                segment_id=p.segment.id,
                since=p.segment.started_at / 1000 - self._offset,
                box=p.track.box,
                pose=p.pose,
                fresh=p.pose_at == self._clock,
                walking=p.posture.state == WALKING,
                observed=p.track.observed,
            )
            for p in self._persons()
        ]
        found = None  # nothing the detector found earlier is evidence of anything now
        if observation.detector_ran:
            found = observation.objects + observation.weak_objects
        notes = self._interactions.update(self._clock, found, people, image, self._camera)
        self._keep_actions(self._interactions.take_ended())
        for note in sorted(notes, key=lambda note: note.at):
            self._tell(note)

    def _tell(self, note: Note) -> None:
        person = self.people.get(note.track_id)
        at, began = self._real(note.at), self._real(note.began)
        if person is not None:
            at = max(at, person.segment.started_at)
        detail = {
            "object": note.item,
            "category": note.category,
            "hand": note.hand,
            "began": min(began, at),
            "seconds": _round(note.seconds, 1),
            "quality": note.quality,
            "signs": _signs(note.signs),
            "action": note.doing,
        }
        self._event(note.kind, at, person, detail={k: v for k, v in detail.items() if v})

    def _keep_actions(self, doings: list[Doing]) -> None:
        """Save actions as far as they have got."""
        for doing in doings:
            started = self._real(doing.since)
            self._emit(
                Action(
                    id=doing.id,
                    session_id=self.session_id,
                    segment_id=doing.segment_id,
                    track_id=doing.track_id,
                    kind=doing.kind,
                    started_at=started,
                    ended_at=max(started, self._real(doing.until)),
                    object=doing.item,
                    category=doing.category,
                    hand=doing.hand,
                    quality=doing.quality,
                    signs=_signs(doing.signs),
                    source=doing.source,
                )
            )

    def _doing_view(self, doing: Doing) -> dict:
        return {
            "id": doing.id,
            "kind": doing.kind,
            "object": doing.item,
            "category": doing.category,
            "hand": doing.hand,
            "since": self._real(doing.since),
            "seconds": round(max(0.0, self._clock - doing.since), 1),
            "quality": doing.quality,
            "signs": _signs(doing.signs),
            "source": doing.source,
        }

    def _doings_of(self, person: Person, paths: bool) -> dict:
        """What someone is doing, the most telling first, what they did last, and their fingers,
        if just read. With `paths`, what each way of recognising made of them too."""
        if self._interactions is None:
            return {}
        track_id = person.track.track_id
        done = self._interactions.last_done(track_id)
        return {
            "actions": [self._doing_view(d) for d in self._interactions.doings(track_id)],
            "last_action": done
            and {
                "kind": done.kind,
                "category": done.category,
                "quality": done.quality,
                "ended_at": self._real(done.until),
                "seconds": round(done.until - done.since, 1),
            },
            **({"paths": self._interactions.diagnosis(track_id)} if paths else {}),
            "hands": {
                side: {
                    "points": [[round(x, 1), round(y, 1)] for x, y in hand.points.tolist()],
                    "grasp": hand.grasp,
                    "openness": round(hand.openness, 2),
                    "direction": round(hand.direction),
                    "age": round(self._clock - hand.time, 1),
                }
                for side, hand in self._interactions.fingers(track_id).items()
            },
        }

    def _things_view(self) -> dict:
        """The things followed, and what is between them and the people."""
        told = self._interactions
        items = []
        for item in told.items.confirmed():
            holder = told.holder(item)
            items.append(
                {
                    "id": item.id,
                    "category": item.category,
                    "number": item.number,
                    "state": item.state,
                    "portable": item.portable,
                    "bbox": list(_whole(item.box)),
                    # Seen in this frame. If not, the box is where it was, or beside the hand
                    # that holds it (`predicted`)
                    "observed": item.observed,
                    "predicted": item.guided,
                    "last_seen": self._real(item.last_seen),
                    "age": round(self._clock - item.last_seen, 1),
                    "confidence": round(item.confidence, 2),  # of that detection
                    "tracking": round(item.trust(self._clock), 2),
                    # Across all kinds, and the same if it turns out to be another kind
                    "track": item.track,
                    "since": self._real(item.first_seen),
                    "sources": sorted(item.sources),  # "whole" picture, "closer" look
                    "stability": round(item.stability, 2),  # evidence for its name, of all lately
                    "uncertainty": round(item.uncertainty, 3),
                    "alternatives": item.alternatives(5),
                    "reason": item.reason,  # why it is believed to be there
                    "held_by": holder[0].track_id if holder else None,
                    "hand": holder[1].hold.hand if holder else None,
                }
            )
        return {
            "object_tracks": items,
            "relationships": [
                relation | {"since": None if since is None else self._real(since)}
                for relation in told.relationships()
                for since in (relation["since"],)
            ],
        }

    def _inspection(self, observation: Observation) -> dict:
        """What became of every object detected in this frame, and where it was looked closer."""
        told = self._interactions
        found = []
        for candidate in told.items.candidates:
            sighting, item = candidate.sighting, candidate.item
            confirmed = item is not None and item.number > 0
            found.append(
                {
                    "names": _named(sighting.scores),  # strongest first, all the detector's own
                    "whole": _round(max(sighting.whole.values(), default=None), 2),
                    "closer": _round(max(sighting.closer.values(), default=None), 2),
                    "bbox": list(_whole(sighting.box)),
                    "state": "confirmed" if confirmed else "ignored" if item is None else "unsure",
                    "id": item.id if confirmed else None,
                    "track": item.track if confirmed else None,
                    "lately": None if item is None else _named(item.names),
                    "seconds": None if item is None else round(self._clock - item.first_seen, 1),
                    "reason": candidate.reason,
                }
            )
        for thing in observation.objects:
            if thing.label not in TRACKED:
                found.append(
                    {
                        "names": [[thing.label, round(thing.confidence, 2)]],
                        "whole": round(thing.confidence, 2),
                        "closer": None,
                        "bbox": list(thing.bbox),
                        "state": "ignored",
                        "id": None,
                        "track": None,
                        "lately": None,
                        "seconds": None,
                        "reason": "Not a kind that is followed",
                    }
                )
        return {
            "candidates": found,
            "crops": [
                {
                    "bbox": list(look.place),
                    "why": look.why,
                    "hands": list(look.hands),
                    "track_id": look.track_id,
                    "ms": round(look.took, 1),
                    "found": [_seen_there(thing) for thing in look.found],
                    "left_out": [
                        _seen_there(thing) | {"reason": why} for thing, why in look.left_out
                    ],
                }
                for look in told.looked
            ],
            "hands": told.hands_at(),
        }

    # Faces

    def _recognise(self, image: np.ndarray, now: int) -> int:
        """Compare faces with the enrolled ones, for the people due a look. Keeps no faces."""
        if self._faces is None:
            return 0
        due = [
            p
            for p in self.people.values()  # candidates too: naming them is held back as well
            if p.track.observed
            and p.segment.reliable
            and p.segment.source != MANUAL
            and p.face_due <= self._clock
        ]
        if not due:
            return 0
        gallery = self._gallery()
        self._recognition = "on" if gallery else "nobody_enrolled"
        if not gallery:
            for person in due:
                person.face_due = self._clock + FACE_CHECK
            return 0
        seen = [p for p in self.people.values() if p.track.observed]
        looked = 0
        for person in due:
            settled = person.segment.status == RECOGNISED and person.returned is None
            person.face_due = self._clock + (FACE_CHECK if settled else FACE_LOOK)
            found = self._faces.find_in(image, _head(person), FACE_LEAST)
            face = _face_of(person, found, seen)
            if face is None:
                continue
            measured = self._faces.embed(image, face)
            who, best = match(measured, gallery)
            person.looks = [*person.looks[-(LOOKS_KEPT - 1) :], (now, measured)]
            if who is not None:
                person.votes = [*person.votes[-(MAX_VOTES - 1) :], (now, who)]
            elif best < UNLIKE and face.width >= FACE_CLEAR:  # in between, it says nothing
                person.votes = [*person.votes[-(MAX_VOTES - 1) :], (now, STRANGER)]
            looked += 1
            self._decide(person)
        return looked

    def _together(self, person: Person, since: int = 0) -> tuple[int | None, float]:
        """Who the latest looks at someone's face, taken as one, say they are, and how alike."""
        looks = [measured for ms, measured in person.looks if ms >= since]
        if self._faces is None or len(looks) < KNOWN_VOTES:
            return None, 1.0
        return match(average(looks), self._gallery())

    def _decide(self, person: Person) -> None:
        """Name a segment from its faces, cautiously, or notice it has become someone else."""
        segment = person.segment
        if segment.source == MANUAL or not segment.reliable:
            return
        if segment.status == RECOGNISED:
            recent = person.votes[-SWITCH_WINDOW:]
            rivals = Counter(w for _, w in recent if w not in (STRANGER, segment.person_id))
            if rivals and max(rivals.values()) >= SWITCH_VOTES:
                rival = max(rivals, key=rivals.get)
                self._split(person, next(ms for ms, w in recent if w == rival), "identity_conflict")
            elif person.returned is not None:
                since = [w for ms, w in person.votes if ms >= person.returned]
                who, best = self._together(person, person.returned)
                if best < UNLIKE:
                    self._split(person, person.returned, "not_recognised")
                elif since.count(segment.person_id) >= KNOWN_VOTES or who == segment.person_id:
                    person.returned = None
            return
        before = segment.status
        counts = Counter(w for _, w in person.votes)
        known = sorted(((n, w) for w, n in counts.items() if w != STRANGER), reverse=True)
        if person.likely is not None and any(
            n >= RIVAL_VOTES and who != person.likely[0] for n, who in known
        ):
            person.likely, person.not_likely = None, True
        together, alike = self._together(person)
        best = None
        if known and known[0][0] >= KNOWN_VOTES and all(n < RIVAL_VOTES for n, _ in known[1:]):
            best = known[0][1]
        elif len(known) == 1 and known[0][1] == together:
            best = together  # fewer were clear one by one, but none was of anyone else
        if best is not None:
            if any(p is not person and p.segment.person_id == best for p in self.people.values()):
                segment.status = AMBIGUOUS  # they are someone else in view already
            elif self._was.get(best, segment.started_at) > segment.started_at:
                # They were someone else for part of this segment: only what came after can
                # be them. The faces since then decide the segment that begins there.
                self._split(person, self._was[best], "identity_overlap")
                return
            else:
                segment.person_id, segment.source, segment.status = best, FACE, RECOGNISED
                person.likely = None
                for other in self.people.values():  # nobody is two people
                    if other.likely is not None and other.likely[0] == best:
                        other.likely = None
        elif sum(n >= RIVAL_VOTES for n, _ in known) >= 2:
            segment.status = AMBIGUOUS
        elif (
            counts[STRANGER] >= STRANGER_VOTES
            and alike < UNLIKE
            and not any(n >= RIVAL_VOTES for n, _ in known)
        ):
            segment.status = STRANGER
            person.likely = None
        if segment.status != before:
            self._emit(segment)
            if segment.status == RECOGNISED:
                self._event("identity_recognised", self._last_ms, person, segment.person_id)

    # Clothing: only ever who someone probably is, a moment after it was known

    def _part(self, person: Person) -> None:
        """Remember what someone wore as it becomes uncertain where they are."""
        if person.wearing is None or not person.verified or person.wear_looks < WEAR_LOOKS:
            return
        seen_at = min(self._clock, person.track.last_seen)
        who, at = person.segment.person_id, seen_at
        if who is None and person.likely is not None:  # no more certain than it was before
            who, _, at = person.likely
        self._parted = [p for p in self._parted if who is None or p.person_id != who] + [
            Parted(
                who,
                person.wearing,
                at,
                person.track.track_id,
                seen_at,
                person.segment.started_at,
                person.last_seen,
            )
        ]

    def _compare_clothes(self, image: np.ndarray) -> None:
        """Note what everyone wears, and who those with no name probably are.

        Someone is probably who they were a moment ago if they are dressed clearly more like them
        than like anyone else lost since, and nobody else in view is dressed as much like them.
        It is shown as likely and kept out of the history, which waits for a face or the owner.
        """
        self._parted = [p for p in self._parted if self._clock - p.known_at <= LIKELY_WITHIN]
        seen = [p for p in self._persons() if p.track.observed]
        for person in seen:
            if person.likely is not None and self._clock - person.likely[2] > LIKELY_FOR:
                person.likely = None
            if person.crowded or person.wear_due > self._clock:
                continue
            others = [p.track.box for p in seen if p is not person]
            if any(_share(person.track.box, box) > LOOK_OVERLAP for box in others):
                continue
            person.wear_due = self._clock + WEAR_LOOK
            now = appearance.look(image, person.track.box, person.pose)
            if now is None:
                continue
            before = person.wearing
            person.wearing = now if before is None else 0.7 * before + 0.3 * now
            person.wear_looks += 1
        if not any(p.person_id is not None for p in self._parted):
            return
        taken = {p.segment.person_id for p in self.people.values()} | {
            p.likely[0] for p in self.people.values() if p.likely is not None
        }
        open_ = [
            p
            for p in seen
            if p.segment.reliable
            and p.segment.status in (UNIDENTIFIED, AMBIGUOUS)
            and p.likely is None
            and not p.not_likely
        ]
        if any(p.wear_looks < WEAR_LOOKS for p in open_):
            return  # until everyone it could be has been looked at
        for person in open_:
            for lost in self._parted:
                if lost.person_id is None or lost.person_id in taken:
                    continue
                if person.track.first_seen - lost.seen_at > LOST_SECONDS:
                    continue  # they had left by then, and this could be anyone
                alike = appearance.alike(person.wearing, lost.wearing)
                # Someone nameless is surely someone else only if both were followed at once
                alternatives = [
                    (person, p)
                    for p in self._parted
                    if p is not lost
                    and (p.person_id is not None or p.began < lost.ended and lost.began < p.ended)
                ]
                alternatives += [(p, lost) for p in open_ if p is not person]
                others = [appearance.alike(a.wearing, b.wearing) for a, b in alternatives]
                same = lost.track_id == person.track.track_id
                least = ALIKE_SAME_TRACK if same else ALIKE
                by = CLEARLY_SAME_TRACK if same else CLEARLY
                if alike >= least and all(alike - other >= by for other in others):
                    person.likely = (lost.person_id, alike, lost.known_at)
                    taken.add(lost.person_id)
                    break

    # The room

    def _occupancy(self, now: int) -> None:
        """Occupied while anyone confirmed is followed, even out of sight for a moment.

        Someone is followed until LOST_SECONDS after they were last seen, which is the wait
        before a room is empty; it is then empty from when they were last seen.
        """
        persons = self._persons()
        if any(p.track.observed for p in persons):
            self._last_person_ms = now
        state = self._room.state
        if persons:
            if state != OCCUPIED:
                first = min(p.segment.started_at for p in persons)
                self._set_room(OCCUPIED, first)
        elif state == OCCUPIED:
            self._set_room(EMPTY, self._last_person_ms or now)
        elif state == UNCERTAIN:
            waiting = any(t.state == TENTATIVE for t in self._tracker.tracks) or any(
                not p.verified and self._clock - p.track.first_seen <= CANDIDATE_SECONDS
                for p in self.people.values()
            )
            if not waiting and self._clock - self._stretch_clock >= LOST_SECONDS:
                self._set_room(EMPTY, now)

    def _set_room(self, state: str, at: int) -> None:
        room = self._room
        if room is not None:
            if room.state == state:
                return
            at = max(at, room.started_at)
            room.ended_at = at
            self._end(room)
        self._room = RoomInterval(_id(), self.session_id, state, at, at)
        self._occupied_since = at if state == OCCUPIED else None
        if state in (OCCUPIED, EMPTY) and state != self._announced:
            self._announced = state
            self._event("room_occupied" if state == OCCUPIED else "room_empty", at)

    def _checkpoint(self, now: int) -> None:
        """Save what is still going on, so that stopping suddenly loses little."""
        if now < self._next_checkpoint:
            return
        self._next_checkpoint = now + int(CHECKPOINT * 1000)
        for person in self.people.values():
            interval = person.interval
            if interval is not None and person.last_seen > interval.started_at:
                interval.ended_at = person.last_seen
                self._emit(interval)
                self._saved.add(interval.id)
        if self._interactions is not None:
            self._keep_actions(self._interactions.going_on())
        if now > self._room.started_at:
            self._room.ended_at = now
            self._emit(self._room)
            self._saved.add(self._room.id)

    # Doorway (experimental)

    def _door(self) -> tuple | None:
        if self.doorway is None:
            return None
        x1, y1, x2, y2 = self.doorway.box
        width, height = self._size
        return (x1 * width, y1 * height, x2 * width, y2 * height)

    def _check_arrival(self, person: Person) -> None:
        """Someone first seen in the doorway may be arriving, unless they were here already."""
        door = self._door()
        track = person.track
        if door is None or track.first_seen - self._stretch_clock < ALREADY_THERE:
            return
        if _share(track.box, door) < DOORWAY_OVERLAP:
            person.been_in_room = True
            return
        if any(_share(track.box, box) >= BESIDE for _, box in self._recently_left):
            return  # someone lost a moment ago, found again with a new number
        person.from_doorway = True

    def _check_entry(self, person: Person) -> None:
        door = self._door()
        if door is None or _share(person.track.box, door) > INSIDE_ROOM:
            return
        person.been_in_room = True
        if person.from_doorway:
            person.from_doorway = False
            if self._clock - person.track.first_seen <= ENTRY_SECONDS:
                at = self._real(person.track.first_seen)
                self._event("person_entered", at, person, detail={"experimental": True})

    def _check_exit(self, person: Person) -> None:
        door = self._door()
        if door is not None and person.been_in_room:
            if _share(person.last_box or person.track.box, door) >= DOORWAY_OVERLAP:
                detail = {"experimental": True}
                self._event("person_exited", person.last_seen, person, detail=detail)

    # Output

    def _emit(self, record: Record) -> None:
        held = self._holding(record)
        if held is None:
            self._out.records.append(replace(record))
        else:
            held[record.id] = replace(record)

    def _holding(self, record: Record) -> dict | None:
        """Where a candidate's record waits, or None for one to send now."""
        if not self._held:
            return None
        if isinstance(record, Segment | Event | Action):
            return self._held.get(record.track_id)
        if isinstance(record, Interval):
            track_id = self._held_segments.get(record.segment_id)
            return None if track_id is None else self._held.get(track_id)
        return None

    def _event(
        self,
        kind: str,
        at: int,
        person: Person | None = None,
        person_id: int | None = None,
        previous: int | None = None,
        detail: dict | None = None,
    ) -> None:
        event = Event(
            _id(),
            self.session_id,
            kind,
            at,
            person.track.track_id if person else None,
            person.segment.id if person else None,
            person_id,
            previous,
            detail or {},
        )
        held = self._holding(event)
        if held is None:
            self._out.records.append(event)
            self._out.events.append(event)
        else:
            held[event.id] = event

    def _sureness(self, person: Person) -> dict:
        """How sure it is who someone is, by their face, and who they probably are if it isn't.

        Confidence runs from 0.5, just alike enough to be named, to 1 at SURE: a guide, not a
        probability. None where a face didn't name them.
        """
        segment = person.segment
        confidence = alike = None
        looks = [measured for _, measured in person.looks]
        if segment.source == FACE and looks:
            known = self._gallery().get(segment.person_id)
            if known is not None:
                alike = similarity(average(looks), known)
                confidence = min(max(0.5 + 0.5 * (alike - MATCH) / (SURE - MATCH), 0.0), 1.0)
        likely = None
        if person.likely is not None:
            who, clothes, _ = person.likely
            likely = {"person_id": who, "alike": round(clothes, 2)}
        return {
            "confidence": _round(confidence, 2),
            "alike": _round(alike, 2),
            "face_seen": person.looks[-1][0] if person.looks else None,  # ms
            "likely": likely,
        }

    def _view(self, observation: Observation, skeleton: bool, paths: bool, timings: dict) -> dict:
        now = self._last_ms
        room = self._room
        tracks = []
        for person in sorted(self._persons(), key=lambda p: p.track.track_id):
            track, segment, interval = person.track, person.segment, person.interval
            held = max(0, person.last_seen - interval.started_at) if interval else 0
            tracks.append(
                {
                    "track_id": track.track_id,
                    "segment_id": segment.id,
                    "state": track.state,
                    "observed": track.observed,
                    "bbox": list(_whole(track.box)),
                    "confidence": track.confidence,
                    "crowded": person.crowded,
                    "identity": {
                        "person_id": segment.person_id,
                        "source": segment.source,
                        "status": segment.status,
                        **self._sureness(person),
                    },
                    "posture": {
                        "state": person.posture.state if interval else UNKNOWN,
                        "since": interval.started_at if interval else None,
                        "seconds": round(held / 1000, 1),
                        **_certainty(person, self._clock, interval is not None),
                    },
                    "speed": _round(person.movement.speed(), 2),
                    "verified_by": person.evidence.verified_by,
                    "observed_seconds": round((person.observed_ms + held) / 1000, 1),
                    "first_seen": self._real(track.first_seen),
                    # Only where they are seen: a pose of someone out of sight is out of date.
                    "pose": _pose_view(
                        person.pose if track.observed else None,
                        skeleton,
                        self._clock - person.pose_at,
                    ),
                    **self._doings_of(person, paths),
                }
            )
        return {
            "session_id": self.session_id,
            "room": {
                "occupancy": room.state,
                "since": room.started_at,
                "visible": len(observation.people),
                "followed": sum(1 for p in self._persons() if p.track.observed),
                "missing": sum(1 for p in self._persons() if p.track.state == LOST),
                "tentative": sum(1 for t in self._tracker.tracks if t.state == TENTATIVE),
                "unverified": len(self.people) - len(self._persons()) + len(self._things),
                "left": self._left,
                "occupied_seconds": None
                if self._occupied_since is None
                else round((now - self._occupied_since) / 1000, 1),
                "last_person_at": self._last_person_ms,
                "covered_seconds": round((self._covered_ms + now - self._stretch_ms) / 1000, 1),
                "gaps": self._gaps,
                "recognition": self._recognition,
            },
            "tracks": tracks,
            # Confirmed boxes not yet shown to be people, and things: not counted, nothing kept
            "candidates": [
                {
                    "track_id": t.track_id,
                    "observed": t.observed,
                    "bbox": list(_whole(t.box)),
                    "confidence": t.confidence,
                    "seconds": round(self._clock - t.first_seen, 1),
                    # Why not yet counted: how sure detection has been on average (against
                    # VERIFY_CONFIDENCE), and whether anyone looked for a face in it
                    "mean_confidence": _round(e.confidence[0] / max(e.confidence[1], 1), 2),
                    "face_looked": e.face_due > 0,
                }
                for t, e in sorted(
                    [(p.track, p.evidence) for p in self.people.values() if not p.verified]
                    + list(self._things.values()),
                    key=lambda pair: pair[0].track_id,
                )
            ],
            **(self._things_view() if self._interactions is not None else {}),
            "events": [event.to_dict() for event in self._out.events],
            "metrics": {k: round(v, 1) if isinstance(v, float) else v for k, v in timings.items()},
        }


def _named(scores: dict) -> list:
    """Names and how sure of each, strongest first."""
    return [[name, round(score, 2)] for name, score in sorted(scores.items(), key=lambda s: -s[1])]


def _seen_there(thing: Detection) -> dict:
    return {
        "name": TRACKED.get(thing.label, thing.label),
        "confidence": round(thing.confidence, 2),
        "bbox": [round(v) for v in thing.bbox],
    }


def _head(person: Person) -> tuple:
    """Where to look for someone's face: the top of their box, or all of it if they lie down."""
    x1, y1, x2, y2 = person.track.box
    margin = 0.05 * (y2 - y1)
    bottom = y2 if person.posture.state == LYING else y1 + HEAD * (y2 - y1)
    return (x1 - margin, y1 - margin, x2 + margin, bottom + margin)


def _face_of(person: Person, faces: list, seen: list[Person]):
    """The largest face that is clearly this person's and nobody else's, if any."""
    x1, y1, x2, y2 = person.track.box
    lying = person.posture.state == LYING
    mine = []
    for face in faces:
        fx, fy, fw, fh = (float(v) for v in face.box)
        centre = (fx + fw / 2, fy + fh / 2)
        if [p for p in seen if _contains(p.track.box, centre)] != [person]:
            continue  # in nobody's box, or in more than one
        if not lying and centre[1] > y1 + HEAD * (y2 - y1):
            continue
        pose = person.pose
        if pose is not None and pose.seen(0):
            nose, margin = pose.points[0, :2], 0.25 * fw
            if not (fx - margin <= nose[0] <= fx + fw + margin):
                continue
            if not (fy - margin <= nose[1] <= fy + fh + margin):
                continue
        mine.append(face)
    return max(mine, key=lambda face: face.box[2], default=None)


def _stood(before: tuple | None, box: tuple) -> tuple:
    """Where someone stands now, from a pose showing them standing on their legs: the tallest
    box seen standing in this place.

    A shorter box where they stood is a body on its way down read as standing (sitting down
    shrinks the box a little at each pose), not a new place to stand. Elsewhere, start again.
    """
    if before is None:
        return box
    height = max(before[3] - before[1], 1.0)
    moved = np.hypot((box[0] + box[2] - before[0] - before[2]) / 2, box[3] - before[3])
    if moved <= STEADY_MOVE * height and box[3] - box[1] < height:
        return before
    return box


def _certainty(person: Person, clock: float, seen: bool) -> dict:
    """How sure the posture is, why it is unknown when it is, why the latest pose disagrees when
    it does, and that the learned model read it when only it could (posture_model).

    Confidence is the share of the last AGREEMENT seconds' readings that agree with the posture,
    weighed by their evidence: 1 when every recent pose clearly shows it, 0 when none does (a
    posture kept only because the body hasn't moved). None while unknown. Not calibrated.
    """
    state = person.posture.state if seen else UNKNOWN
    recent = [(guess, evidence) for _, guess, evidence in person.readings]
    if state == UNKNOWN:
        stale = clock - person.pose_at > STALE_POSE
        reason = NO_POSE if not seen or stale else person.reading.reason
        return {"confidence": None, "reason": reason}
    agreeing = sum(evidence for guess, evidence in recent if guess == state)
    confidence = round(agreeing / len(recent), 2) if recent else 0.0
    disagrees = person.reading.posture != state
    reason = person.reading.reason if disagrees or person.reading.reason == LEARNED else None
    return {"confidence": confidence, "reason": reason}


def _signs(signs: tuple) -> list:
    return [[s.text, None if s.seen is None else bool(s.seen)] for s in signs]


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def _pose_view(pose: Pose | None, skeleton: bool, age: float) -> dict:
    if pose is None:
        return {"available": False}
    view = {"available": True, "age": round(age, 1)}  # seconds since the pose was read
    if skeleton:
        view["points"] = [
            [round(x, 1), round(y, 1), round(v, 2)] for x, y, v in pose.points.tolist()
        ]
    return view


def _since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _whole(box) -> tuple[int, int, int, int]:
    return tuple(int(round(v)) for v in box)


def _contains(box, point) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _share(a, b) -> float:
    """How much two boxes share, as a part of the smaller one."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / smaller if smaller > 0 else 0.0
