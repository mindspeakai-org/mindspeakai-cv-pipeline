"""What the people in one camera's view are doing, over one monitoring session.

`Room` reads each frame's observation (and the frame itself, for poses and faces) and keeps, for
every person it follows:

- a **track**: the same box from frame to frame (`tracking`). Its number means nothing beyond
  this camera and session, and never who someone is.
- a **segment**: a stretch of a track believed to be one person throughout. A segment ends
  whenever that belief weakens: people overlapping (`crowded`), someone vanishing beside others
  or appearing beside them, moving while the camera was off, or several faces of someone else.
  Identity belongs to a segment, never to a track, so a tracking mistake can't hand one person's
  history to another. Time spent overlapping goes to a segment that faces never name.
- a **posture** and how long it has lasted (`posture`), kept as intervals of time.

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
from collections import Counter
from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np

from .faces import FaceReader, identify
from .pose import Pose, PoseEstimator
from .posture import (
    LYING,
    SEATS,
    UNKNOWN,
    WALKING,
    Movement,
    PostureFilter,
    classify,
    combine,
    steady,
)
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
POSES_PER_FRAME = 2
RESHAPED = 0.15  # a box whose height changed by this share since the last pose gets one now
STALE_POSE = 2.0  # seconds after which a pose says nothing about the posture
# Faces: often until someone is named, then now and then, to notice a mistake.
FACE_LOOK, FACE_CHECK = 0.5, 2.0
KNOWN_VOTES = 3  # looks that must agree before a face names someone
RIVAL_VOTES = 2  # looks at anyone else that make it ambiguous instead
STRANGER_VOTES = 3
SWITCH_VOTES, SWITCH_WINDOW = 3, 6  # looks at someone else, of the last few, that end a segment
MAX_VOTES = 30
HEAD = 0.6  # a face must be in this top share of the person's box, unless they lie down
# Doorway (experimental).
DOORWAY_OVERLAP = 0.25  # of the smaller of person and doorway
INSIDE_ROOM = 0.1  # overlap with the doorway under which someone is in the room
ENTRY_SECONDS = 15.0  # to walk from the doorway into the room for it to count as arriving
ALREADY_THERE = 0.5  # seconds: people seen this soon after coverage starts were in the room
# Share of the picture's (weighted) area that must be background, not people, to measure how
# far the camera moved. With less, it is taken to have stayed still.
BACKGROUND = 0.25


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


Record = Segment | Interval | RoomInterval | Event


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
    guess: str = UNKNOWN  # posture from the latest pose
    pose_at: float = -1.0  # watched time of the latest pose
    pose_due: float = 0.0
    pose_height: float = 0.0  # box height at the latest pose
    anchor: tuple | None = None  # the box when the posture was last seen in a pose
    face_due: float = 0.0
    votes: list[tuple[int, int | str]] = field(default_factory=list)  # (ms, person or STRANGER)
    observed_ms: int = 0  # posture intervals ended so far on this track
    crowded: bool = False
    hidden: tuple[int, float, set[int]] | None = None  # vanished beside others: ms, clock, who
    gap_box: tuple | None = None  # where they were when coverage stopped
    last_box: tuple | None = None  # where they were when last seen
    from_doorway: bool = False
    been_in_room: bool = False


class Room:
    """One camera, one monitoring session. Not safe to share between threads."""

    def __init__(
        self,
        session_id: str,
        pose: PoseEstimator | None = None,
        faces: FaceReader | None = None,
        gallery=dict,
        doorway: Doorway | None = None,
    ):
        """`gallery()` gives everyone's enrolled faces, and is asked again before each look.

        Without `pose` there are no postures but walking; without `faces` nobody is recognised.
        """
        self.session_id = session_id
        self.doorway = doorway
        self._pose = pose
        self._faces = faces
        self._gallery = gallery
        self._tracker = Tracker()
        self.people: dict[int, Person] = {}  # by track number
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
        self._size = (0, 0)  # the frame's width and height
        self._small: np.ndarray | None = None  # the last frame, tiny and grey
        self._window: np.ndarray | None = None
        self._small_people: list[tuple] = []  # their boxes in it
        self._camera = np.zeros(2)  # how far the picture has moved, in pixels, while watching
        self._recognition = "off" if faces is None else "on"
        self._was: dict[int, int] = {}  # person: when an ended segment of theirs ended, latest
        self._out = Update()

    # What the caller tells it

    def observe(
        self, observation: Observation, image: np.ndarray, skeleton: bool = False
    ) -> Update:
        """Take in one analysed frame. Frames must come in time order."""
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

        timings = {}
        start = time.perf_counter()
        self._follow_camera(image, [d.bbox for d in observation.people + observation.weak_people])
        ended = self._tracker.update(self._clock, observation.people, observation.weak_people)
        for track in ended:
            if track.track_id in self.people:
                self._leave(self.people[track.track_id], "left_view")
        self._welcome()
        self._follow(now)
        timings["tracking_ms"] = _since(start)

        start = time.perf_counter()
        timings["poses"] = self._postures(observation.objects, image)
        timings["pose_ms"] = _since(start)
        start = time.perf_counter()
        timings["faces"] = self._recognise(image, now)
        timings["face_ms"] = _since(start)

        self._occupancy(now)
        self._checkpoint(now)
        self._out.view = self._view(observation, skeleton, timings)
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
        person = next((p for p in self.people.values() if p.segment.id == segment_id), None)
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
                    self._emit(other.segment)
                    self._event("identity_cleared", at, other, previous=person_id)
        segment = person.segment
        before = segment.person_id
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
        for person in self.people.values():
            person.votes = [vote for vote in person.votes if vote[1] != person_id]
            if person.segment.person_id != person_id:
                continue
            at = max(self._last_ms, person.segment.started_at)
            person.segment = self._segment(person.track.track_id, at, person.segment.reliable)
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
        return self._out

    def ended_as(self, person_id: int, ended_at: int) -> None:
        """A segment of this session that has ended was given to someone, by the caller.

        Faces then won't name anyone in view as them for a time that overlaps it.
        """
        self._was[person_id] = max(self._was.get(person_id, ended_at), ended_at)

    def live_segments(self) -> set[str]:
        return {person.segment.id for person in self.people.values()}

    def ongoing(self) -> tuple[list[tuple[Interval, int | None]], RoomInterval | None]:
        """What is going on and saved only now and then, as far as it has got.

        The posture intervals going on, each with who its segment is, and the room's state.
        """
        intervals = [
            (replace(p.interval, ended_at=p.last_seen), p.segment.person_id)
            for p in self.people.values()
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
        is measured on the background only: people, in this frame or the last, are left out, or
        someone walking across a large part of the picture would seem to move the camera.
        """
        height, width = image.shape[:2]
        size = (160, max(8, round(160 * height / width)))
        scale = 160 / width
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        boxes = [tuple(round(v * scale) for v in box) for box in people]
        if self._small is not None and self._small.shape == small.shape:
            if self._window is None or self._window.shape != small.shape:
                self._window = cv2.createHanningWindow(size, cv2.CV_32F)
            window = self._window.copy()
            for x1, y1, x2, y2 in boxes + self._small_people:
                window[max(0, y1 - 1) : y2 + 1, max(0, x1 - 1) : x2 + 1] = 0
            if window.sum() >= BACKGROUND * self._window.sum():
                (dx, dy), response = cv2.phaseCorrelate(self._small, small, window)
                if response > 0.2 and np.hypot(dx, dy) > 0.5:
                    self._camera += np.array([dx, dy]) / scale
        self._small, self._small_people = small, boxes

    # People

    def _welcome(self) -> None:
        """Start following newly confirmed tracks, from when they were first seen."""
        for track in self._tracker.tracks:
            if track.state != CONFIRMED or track.track_id in self.people:
                continue
            first = self._real(track.first_seen)
            person = Person(
                track=track,
                segment=self._segment(track.track_id, first),
                posture=PostureFilter(track.first_seen),
                last_seen=self._last_ms,
            )
            person.interval = Interval(_id(), person.segment.id, UNKNOWN, first, first)
            self.people[track.track_id] = person
            self._event("person_observed", first, person)
            # Someone appearing beside others may have been hidden in one of their boxes.
            for other in self.people.values():
                if other is person or not other.track.observed:
                    continue
                if other.track.first_seen >= track.first_seen:
                    continue  # they came into view together
                if _share(other.track.box, track.box) >= BESIDE:
                    self._split(other, first, "appeared_beside")
            self._check_arrival(person)

    def _follow(self, now: int) -> None:
        """Keep each segment honest about who it is: gaps, crowding, and people hiding others."""
        for person in self.people.values():
            track = person.track
            if not track.observed:
                if person.interval is not None and self._clock - track.last_seen > ABSENT_KEEP:
                    self._end_interval(person, person.last_seen)
                if person.was_observed:
                    beside = {
                        other.track.track_id
                        for other in self.people.values()
                        if other is not person
                        and other.track.observed
                        and _share(other.track.box, track.box) >= BESIDE
                    }
                    if beside and person.gap_box is None:
                        person.hidden = (person.last_seen, track.last_seen, beside)
                person.was_observed = False
                continue

            moved = person.gap_box is not None and (
                overlap(_whole(person.gap_box), _whole(track.box)) < MOVED_IN_GAP
            )
            if moved:  # whoever they were ends when last seen, before the gap
                self._split(person, person.last_seen, "moved_during_gap", resume=now)
            elif person.hidden is not None and self._clock - person.hidden[1] > HIDDEN_GRACE:
                self._split(person, now, "was_hidden")
            if person.interval is None:  # back after a gap or a long absence
                # Back in the place and shape of the posture they were last seen in, they keep
                # it, as they would have without the gap. The gap itself counts for nothing.
                kept = person.posture.state if steady(person.anchor, track.box) else UNKNOWN
                person.posture = PostureFilter(self._clock, kept)
                person.pose, person.guess, person.pose_due = None, UNKNOWN, self._clock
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

    def _leave(self, person: Person, reason: str, announce: bool = True) -> None:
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
        self._recently_left = [
            (clock, box) for clock, box in self._recently_left if self._clock - clock < ABSENT_KEEP
        ] + [(self._clock, person.last_box or person.track.box)]
        self._left += 1
        del self.people[person.track.track_id]
        if self._pose is not None:
            self._pose.release((self.session_id, person.track.track_id))

    # Segments and intervals

    def _segment(self, track_id: int, at: int, reliable: bool = True) -> Segment:
        status = UNIDENTIFIED if reliable else SUSPENDED
        segment = Segment(_id(), self.session_id, track_id, at, reliable=reliable, status=status)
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
        old.ended_at, old.ended_by = at, reason
        self._emit(old)
        if old.person_id is not None:
            self.ended_as(old.person_id, at)
        begin = max(at, resume)
        person.segment = self._segment(person.track.track_id, begin, reliable)
        person.votes = [vote for vote in person.votes if vote[0] >= begin]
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
            self._emit(interval)

    # Postures

    def _postures(self, objects: list[Detection], image: np.ndarray) -> int:
        """Read poses for those most overdue, then move everyone's posture on."""
        seen = [p for p in self.people.values() if p.track.observed]
        poses = 0
        if self._pose is not None:
            furniture = [o for o in objects if o.label in SEATS]
            for person in seen:
                height = person.track.box[3] - person.track.box[1]
                if person.pose_height and abs(height / person.pose_height - 1) > RESHAPED:
                    person.pose_due = min(person.pose_due, self._clock)
            due = sorted((p for p in seen if p.pose_due <= self._clock), key=lambda p: p.pose_due)
            for person in due[:POSES_PER_FRAME]:
                box = person.track.box
                others = [p.track.box for p in seen if p is not person]
                key = (self.session_id, person.track.track_id)
                person.pose = self._pose.estimate(
                    image, key, box, round(self._clock * 1000), others
                )
                person.guess = classify(person.pose, box, furniture)
                person.pose_at, person.pose_height = self._clock, box[3] - box[1]
                settled = not person.posture.settling and person.posture.state != WALKING
                person.pose_due = self._clock + (POSE_SLOW if settled else POSE_FAST)
                poses += 1
        for person in seen:
            box = person.track.box
            fresh = person.pose_at == self._clock and person.pose is not None
            guess = person.guess if self._clock - person.pose_at <= STALE_POSE else UNKNOWN
            walking = person.posture.state == WALKING
            guess = combine(guess, person.movement.speed(), walking, box)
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

    # Faces

    def _recognise(self, image: np.ndarray, now: int) -> int:
        """Compare faces with the enrolled ones, for the people due a look. Keeps no faces."""
        if self._faces is None:
            return 0
        due = [
            p
            for p in self.people.values()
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
        found = self._faces.find(image)
        seen = [p for p in self.people.values() if p.track.observed]
        looked = 0
        for person in due:
            settled = person.segment.status == RECOGNISED
            person.face_due = self._clock + (FACE_CHECK if settled else FACE_LOOK)
            face = _face_of(person, found, seen)
            if face is None:
                continue
            who = identify(self._faces.embed(image, face), gallery)
            person.votes = [
                *person.votes[-(MAX_VOTES - 1) :],
                (now, STRANGER if who is None else who),
            ]
            looked += 1
            self._decide(person)
        return looked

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
            return
        before = segment.status
        counts = Counter(w for _, w in person.votes)
        known = sorted(((n, w) for w, n in counts.items() if w != STRANGER), reverse=True)
        if known and known[0][0] >= KNOWN_VOTES and all(n < RIVAL_VOTES for n, _ in known[1:]):
            best = known[0][1]
            if any(p is not person and p.segment.person_id == best for p in self.people.values()):
                segment.status = AMBIGUOUS  # they are someone else in view already
            elif self._was.get(best, segment.started_at) > segment.started_at:
                # They were someone else for part of this segment: only what came after can
                # be them. The faces since then decide the segment that begins there.
                self._split(person, self._was[best], "identity_overlap")
                return
            else:
                segment.person_id, segment.source, segment.status = best, FACE, RECOGNISED
        elif sum(n >= RIVAL_VOTES for n, _ in known) >= 2:
            segment.status = AMBIGUOUS
        elif counts[STRANGER] >= STRANGER_VOTES and not any(n >= RIVAL_VOTES for n, _ in known):
            segment.status = STRANGER
        if segment.status != before:
            self._emit(segment)
            if segment.status == RECOGNISED:
                self._event("identity_recognised", self._last_ms, person, segment.person_id)

    # The room

    def _occupancy(self, now: int) -> None:
        """Occupied while anyone confirmed is followed, even out of sight for a moment.

        Someone is followed until LOST_SECONDS after they were last seen, which is the wait
        before a room is empty; it is then empty from when they were last seen.
        """
        if any(p.track.observed for p in self.people.values()):
            self._last_person_ms = now
        state = self._room.state
        if self.people:
            if state != OCCUPIED:
                first = min(p.segment.started_at for p in self.people.values())
                self._set_room(OCCUPIED, first)
        elif state == OCCUPIED:
            self._set_room(EMPTY, self._last_person_ms or now)
        elif state == UNCERTAIN:
            waiting = any(t.state == TENTATIVE for t in self._tracker.tracks)
            if not waiting and self._clock - self._stretch_clock >= LOST_SECONDS:
                self._set_room(EMPTY, now)

    def _set_room(self, state: str, at: int) -> None:
        room = self._room
        if room is not None:
            if room.state == state:
                return
            at = max(at, room.started_at)
            room.ended_at = at
            if room.ended_at > room.started_at:
                self._emit(room)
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
        if now > self._room.started_at:
            self._room.ended_at = now
            self._emit(self._room)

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
        self._out.records.append(replace(record))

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
        self._out.records.append(event)
        self._out.events.append(event)

    def _view(self, observation: Observation, skeleton: bool, timings: dict) -> dict:
        now = self._last_ms
        room = self._room
        tracks = []
        for person in sorted(self.people.values(), key=lambda p: p.track.track_id):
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
                    },
                    "posture": {
                        "state": person.posture.state if interval else UNKNOWN,
                        "since": interval.started_at if interval else None,
                        "seconds": round(held / 1000, 1),
                    },
                    "observed_seconds": round((person.observed_ms + held) / 1000, 1),
                    "first_seen": self._real(track.first_seen),
                    # Only where they are seen: a pose of someone out of sight is out of date.
                    "pose": _pose_view(person.pose if track.observed else None, skeleton),
                }
            )
        return {
            "session_id": self.session_id,
            "room": {
                "occupancy": room.state,
                "since": room.started_at,
                "visible": len(observation.people),
                "followed": sum(1 for p in self.people.values() if p.track.observed),
                "missing": sum(1 for p in self.people.values() if p.track.state == LOST),
                "tentative": sum(1 for t in self._tracker.tracks if t.state == TENTATIVE),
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
            "events": [event.to_dict() for event in self._out.events],
            "metrics": {k: round(v, 1) if isinstance(v, float) else v for k, v in timings.items()},
        }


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


def _pose_view(pose: Pose | None, skeleton: bool) -> dict:
    if pose is None:
        return {"available": False}
    view = {"available": True}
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
