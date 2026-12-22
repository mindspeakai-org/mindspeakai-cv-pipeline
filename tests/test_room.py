"""The room's people, postures, identities and history, on scripted scenes.

These are controlled simulations: boxes and faces are made up, and a stand-in pose reader draws
a skeleton for whatever posture a box's shape suggests. HUMAN_INTELLIGENCE.md has the results on
real recordings.
"""

import json
from collections import Counter, defaultdict

import cv2
import numpy as np
import pytest
from human import skeleton

from cvpipeline import room as rooms
from cvpipeline.faces import Face
from cvpipeline.posture_model import PostureModel, Tree
from cvpipeline.room import (
    AMBIGUOUS,
    ASSIGNED,
    CLEARED,
    EMPTY,
    MANUAL,
    OCCUPIED,
    PAUSED,
    RECOGNISED,
    STRANGER,
    SUSPENDED,
    UNAVAILABLE,
    UNCERTAIN,
    UNIDENTIFIED,
    Doorway,
    Interval,
    Room,
    RoomInterval,
    Segment,
)
from cvpipeline.scene import Detection, Observation
from cvpipeline.tracking import LOST_SECONDS

WIDTH, HEIGHT = 640, 360
PICTURE = np.random.default_rng(0).integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)


def standing(x, y=60):
    return (x, y, x + 60, y + 240)


def sitting(x, y=140):
    return (x, y, x + 130, y + 160)


@pytest.fixture(autouse=True)
def rules_alone(monkeypatch):
    """These tests are of the rules; the learned model is tested where a test turns it on."""
    monkeypatch.setattr(rooms, "POSTURE_MODEL", None)


def posture_of(box):
    """What a stand-in pose reader sees in a box of this shape."""
    width, height = box[2] - box[0], box[3] - box[1]
    if height > 1.6 * width:
        return "standing"
    if width > 1.25 * height:
        return "lying"
    return "sitting"


class Poses:
    """Stands in for PoseEstimator."""

    def __init__(self):
        self.released = []

    def estimate(self, image, key, box, time_ms, others=()):
        return skeleton(box, posture_of(box), time_ms / 1000)

    def release(self, key):
        self.released.append(key)


EMBEDDINGS = {person: np.eye(16, dtype=np.float32)[person] for person in range(16)}
STRANGER_FACE = 15


class Faces:
    """Stands in for FaceReader: shows the faces the scene says are at the top of each box."""

    def __init__(self):
        self.showing = []  # (person box, enrolled person or STRANGER_FACE)
        self.looked = 0

    def find(self, image):
        self.looked += 1
        faces = []
        for (x1, y1, x2, _), who in self.showing:
            size = 0.4 * (x2 - x1) if x2 - x1 >= 150 else 60
            box = np.array([(x1 + x2 - size) / 2, y1 + 5, size, size], np.float32)
            faces.append(Face(box, np.array([who])))
        return faces

    def find_in(self, image, box, least):
        return self.find(image)

    def embed(self, image, face):
        return EMBEDDINGS[int(face.raw[0])]

    def face_in(self, image, box):
        self.looked += 1
        return (
            0.9
            if any(
                face.contains(_centre(face.box)) and _holds(box, face.box)
                for face in self.find(image)
            )
            else 0.0
        )


def _centre(face_box):
    x, y, width, height = face_box
    return np.array([x + width / 2, y + height / 2])


def _holds(box, face_box):
    x, y = _centre(face_box)
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


GALLERY = {person: EMBEDDINGS[person][None] for person in (1, 2, 3)}


def observation(t, people=(), objects=(), weak=(), confidence=0.9):
    return Observation(
        camera_id="room",
        frame_id=0,
        timestamp_ms=round(t * 1000),
        source="video",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        people=[Detection(0, "person", tuple(map(round, b)), confidence) for b in people],
        objects=[Detection(57, label, box, 0.8) for label, box in objects],
        pets=[],
        inference_ms=1.0,
        processing_fps=None,
        weak_people=[Detection(0, "person", tuple(map(round, b)), 0.2) for b in weak],
    )


class Scene:
    """Plays a scripted scene to a Room and keeps everything it says."""

    def __init__(self, faces=False, gallery=GALLERY, doorway=None, picture=PICTURE):
        self.poses = Poses()
        self.faces = Faces() if faces else None
        self.gallery = dict(gallery)
        self.room = Room("session", self.poses, self.faces, lambda: self.gallery, doorway)
        self.records, self.events, self.views = [], [], {}
        self.picture = picture

    def play(
        self,
        start,
        end,
        people=lambda t: [],
        fps=10,
        objects=(),
        skeleton=False,
        weak=None,
        confidence=0.9,
    ):
        """`people(t)` gives boxes, or (box, face) pairs where face is who it shows, if anyone.

        `weak(t)` gives boxes scored under the reporting threshold.
        """
        for i in range(round((end - start) * fps)):
            t = round(start + i / fps, 3)
            found = [p if isinstance(p[0], tuple) else (p, None) for p in people(t)]
            if self.faces is not None:
                self.faces.showing = [(box, who) for box, who in found if who is not None]
            picture = self.picture(t) if callable(self.picture) else self.picture
            weak_boxes = weak(t) if weak else ()
            update = self.room.observe(
                observation(t, [box for box, _ in found], objects, weak_boxes, confidence),
                picture,
                skeleton,
            )
            self.keep(update)
            self.views[t] = update.view

    def close(self):
        return self.keep(self.room.close())

    def keep(self, update):
        if update is not None:
            self.records += update.records
            self.events += update.events
        return update

    def stored(self, kind):
        """What a store would hold: the last of each record, by id."""
        latest = {}
        for record in self.records:
            if isinstance(record, kind):
                latest[record.id] = record
        return latest

    def kinds(self):
        return [event.kind for event in sorted(self.events, key=lambda e: e.at)]

    def postures(self, segment_id=None):
        """Seconds of each posture, for one segment or all."""
        totals = Counter()
        for interval in self.stored(Interval).values():
            if segment_id is None or interval.segment_id == segment_id:
                totals[interval.posture] += (interval.ended_at - interval.started_at) / 1000
        return totals

    def segments(self, track_id):
        found = [s for s in self.stored(Segment).values() if s.track_id == track_id]
        return sorted(found, key=lambda s: s.started_at)

    def check(self):
        """What must hold for any history, however the scene went."""
        segments = self.stored(Segment)
        intervals = self.stored(Interval).values()
        by_track = defaultdict(list)
        for interval in intervals:
            assert interval.ended_at >= interval.started_at
            segment = segments[interval.segment_id]
            assert segment.started_at <= interval.started_at
            if segment.ended_at is not None:
                assert interval.ended_at <= segment.ended_at
            by_track[segment.track_id].append(interval)
        for found in by_track.values():  # one person is in one posture at a time
            found.sort(key=lambda i: i.started_at)
            for before, after in zip(found, found[1:], strict=False):
                assert before.ended_at <= after.started_at
        states = sorted(self.stored(RoomInterval).values(), key=lambda r: r.started_at)
        for before, after in zip(states, states[1:], strict=False):
            assert before.ended_at <= after.started_at and before.state != after.state
        for state in states:
            if state.state in (PAUSED, UNAVAILABLE):  # nothing happens while nobody watches
                for interval in intervals:
                    assert (
                        interval.ended_at <= state.started_at
                        or interval.started_at >= state.ended_at
                    )
        live = {}
        for segment in segments.values():  # one enrolled person is never two people at once
            if segment.person_id is None:
                continue
            end = segment.ended_at if segment.ended_at is not None else float("inf")
            for other_start, other_end in live.get(segment.person_id, []):
                assert end <= other_start or segment.started_at >= other_end
            live.setdefault(segment.person_id, []).append((segment.started_at, end))


def test_an_empty_room_becomes_empty_after_a_wait():
    scene = Scene()
    scene.play(0, 10)
    states = sorted(scene.stored(RoomInterval).values(), key=lambda r: r.started_at)
    assert [s.state for s in states] == [UNCERTAIN]
    assert scene.views[4.9]["room"]["occupancy"] == UNCERTAIN
    assert scene.views[5.0]["room"]["occupancy"] == EMPTY
    assert scene.kinds() == ["monitoring_started", "room_empty"]


def test_scenario_a_one_person_comes_sits_stands_and_leaves():
    def people(t):
        if 6 <= t < 10:
            return [standing(100 * (t - 6))]  # walks in
        if 10 <= t < 20:
            return [sitting(400)]
        if 20 <= t < 25:
            return [standing(400)]
        if 25 <= t < 27:
            return [standing(400 + 100 * (t - 25))]  # walks out
        return []

    scene = Scene()
    scene.play(0, 40, people)
    scene.check()
    [segment] = scene.segments(1)
    totals = scene.postures()
    assert totals["sitting"] == pytest.approx(10.0, abs=0.3)
    assert totals["standing"] == pytest.approx(5.0, abs=0.7)
    assert totals["walking"] == pytest.approx(3.0 + 1.6, abs=1.0)
    assert sum(totals.values()) == pytest.approx(26.9 - 6.0, abs=0.01)  # seen, and no more
    assert segment.started_at == 6000 and segment.ended_at == 26900
    assert scene.kinds() == [
        "monitoring_started",
        "room_empty",
        "person_observed",
        "room_occupied",
        "posture_changed",  # walking
        "posture_changed",  # sitting
        "posture_changed",  # standing
        "posture_changed",  # walking
        "person_left",
        "room_empty",
    ]
    changes = [e.detail["to"] for e in scene.events if e.kind == "posture_changed"]
    assert changes == ["walking", "sitting", "standing", "walking"]
    sat = next(e for e in scene.events if e.detail.get("to") == "sitting")
    assert sat.at == 10000  # dated from when it was first seen, not when it was believed
    empty = [e for e in scene.events if e.kind == "room_empty"][-1]
    assert empty.at == 26900  # empty from when the person was last seen
    assert scene.views[26.9 + LOST_SECONDS - 0.2]["room"]["occupancy"] == OCCUPIED
    assert scene.views[39.9]["room"]["occupancy"] == EMPTY
    live = scene.views[15.0]["tracks"][0]
    assert live["posture"]["state"] == "sitting" and live["posture"]["seconds"] == 5.0
    assert live["track_id"] == 1 and live["observed"]


def test_scenario_b_one_of_two_seated_people_leaves():
    def people(t):
        found = [sitting(60)]
        if t < 15:
            found.append(sitting(400))
        elif t < 18:
            found.append(standing(400 + 100 * (t - 15)))
        return found

    scene = Scene()
    scene.play(0, 30, people)
    assert scene.views[25.0]["tracks"][0]["posture"]["seconds"] == 24.8  # never interrupted
    assert scene.segments(1)[0].ended_at is None
    scene.close()
    scene.check()
    [stayed] = scene.segments(1)
    [went] = scene.segments(2)
    # Postures are read once a track is confirmed, on its third frame.
    assert scene.postures(stayed.id)["sitting"] == pytest.approx(29.9 - 0.2, abs=0.01)
    assert scene.postures(went.id)["sitting"] == pytest.approx(15.0 - 0.2, abs=0.01)
    assert scene.postures(went.id)["walking"] > 1.0
    # Sitting still, they are shown to be people once detected confidently for 0.4 s
    assert all(v["room"]["occupancy"] == OCCUPIED for t, v in scene.views.items() if t >= 0.4)


def test_scenario_c_people_who_cross_are_not_mixed_up():
    # Two people walk towards each other and overlap for a while. While they overlap, nothing
    # says who is who; afterwards the track that went left shows the other person's face, as if
    # the tracker had followed the wrong body.
    def people(t):
        if t < 4:
            left, right = standing(100 + 50 * t), standing(500 - 45 * t)
        elif t < 7:
            left, right = standing(300), standing(320)
        else:
            left, right = standing(300 - 50 * (t - 7)), standing(320 + 50 * (t - 7))
        swapped = t >= 7
        return [(left, 2 if swapped else 1), (right, 1 if swapped else 2)]

    scene = Scene(faces=True)
    scene.play(0, 12, people)
    scene.check()
    first, crowded, after = scene.segments(1)
    assert first.person_id == 1 and first.ended_by == "crowded"
    assert crowded.person_id is None and not crowded.reliable and crowded.status == SUSPENDED
    assert after.person_id == 2 and after.status == RECOGNISED
    assert first.ended_at <= 4000 + 100  # attribution stopped as soon as they overlapped
    # Nobody's time while overlapping went to anyone, and nobody got the other's time before.
    assert scene.postures(crowded.id)
    assert all(scene.segments(2)[i].person_id in (2, None, 1) for i in range(3))
    assert [s.person_id for s in scene.segments(2)] == [2, None, 1]


def test_scenario_d_a_pause_counts_for_nothing():
    scene = Scene()
    scene.play(0, 10, lambda t: [sitting(100)])
    scene.keep(scene.room.camera("paused"))
    assert scene.room.camera("paused").records == []  # saying it twice changes nothing
    scene.play(20, 30, lambda t: [sitting(100)])  # ten seconds later
    scene.close()
    scene.check()
    assert scene.postures()["sitting"] == pytest.approx((9.9 - 0.2) + (29.9 - 20.0), abs=0.01)
    [segment] = scene.segments(1)  # the same person, where they were
    paused = [r for r in scene.stored(RoomInterval).values() if r.state == PAUSED]
    assert [(p.started_at, p.ended_at) for p in paused] == [(9900, 20000)]
    assert "coverage_ended" in scene.kinds() and "coverage_started" in scene.kinds()
    assert scene.views[29.9]["room"]["covered_seconds"] == pytest.approx(9.9 + 9.9, abs=0.01)
    assert scene.views[29.9]["room"]["gaps"] == 1


def test_after_a_pause_someone_still_sitting_where_they_were_is_still_sitting():
    # The pose reader stops seeing their legs, as happens to people sitting low: their posture
    # was held because they kept still, and the pause shouldn't lose it.
    scene = Scene()
    scene.play(0, 10, lambda t: [sitting(100)])
    scene.keep(scene.room.camera("paused"))
    scene.poses.estimate = lambda image, key, box, time_ms, others=(): skeleton(
        box, "sitting", time_ms / 1000, legs=False, knees=False
    )
    scene.play(20, 30, lambda t: [sitting(100)])
    scene.close()
    scene.check()
    assert scene.postures()["sitting"] == pytest.approx((9.9 - 0.2) + (29.9 - 20.0), abs=0.01)
    assert scene.views[25.0]["tracks"][0]["posture"]["state"] == "sitting"


def test_after_a_pause_someone_who_has_stood_up_is_not_still_sitting():
    scene = Scene()
    scene.play(0, 10, lambda t: [sitting(100)])
    scene.keep(scene.room.camera("paused"))
    scene.poses.estimate = lambda image, key, box, time_ms, others=(): skeleton(
        box, "standing", time_ms / 1000, legs=False, knees=False
    )
    scene.play(20, 30, lambda t: [standing(100)])  # standing up in the same place
    scene.close()
    scene.check()
    assert scene.postures()["sitting"] == pytest.approx(9.9 - 0.2, abs=0.01)
    assert scene.views[25.0]["tracks"][0]["posture"]["state"] != "sitting"


def test_a_learned_model_reads_what_the_rules_cannot(monkeypatch, tmp_path):
    # Sitting with legs never seen: the rules can't tell, so the posture is unknown. With a
    # learned model, which says sitting, the model's word is taken, and said to be its.
    def legless(image, key, box, time_ms, others=()):
        return skeleton(box, "sitting", time_ms / 1000, legs=False, knees=False)

    def watch():
        scene = Scene()
        scene.poses.estimate = legless
        scene.play(0, 6, lambda t: [sitting(100)])
        scene.close()
        scene.check()
        return scene

    assert watch().views[5.0]["tracks"][0]["posture"]["state"] == "unknown"
    always = Tree(
        np.array([-1]),
        np.array([-1]),
        np.array([-2]),
        np.array([-2.0]),
        np.array([[0.0, 1.0, 0.0]]),
    )
    model = tmp_path / "model.json"
    model.write_text(
        json.dumps(PostureModel(("lying", "sitting", "standing"), (always,), 0.5).to_dict())
    )
    monkeypatch.setattr(rooms, "POSTURE_MODEL", str(model))
    posture = watch().views[5.0]["tracks"][0]["posture"]
    assert (posture["state"], posture["reason"]) == ("sitting", "learned")


def test_scenario_d_a_lost_camera_is_a_gap_too():
    scene = Scene()
    scene.play(0, 5, lambda t: [sitting(100)])
    scene.keep(scene.room.camera("disconnected"))
    scene.play(8, 12, lambda t: [sitting(100)])
    scene.close()
    scene.check()
    gaps = [r for r in scene.stored(RoomInterval).values() if r.state == UNAVAILABLE]
    assert [(g.started_at, g.ended_at) for g in gaps] == [(4900, 8000)]
    assert scene.postures()["sitting"] == pytest.approx((4.9 - 0.2) + (11.9 - 8.0), abs=0.01)


def test_frames_that_stop_coming_are_a_gap():
    scene = Scene()
    scene.play(0, 5, lambda t: [sitting(100)])
    scene.play(10, 15, lambda t: [sitting(100)])  # no word from the camera
    scene.close()
    scene.check()
    gaps = [r for r in scene.stored(RoomInterval).values() if r.state == UNAVAILABLE]
    assert [(g.started_at, g.ended_at) for g in gaps] == [(4900, 10000)]
    assert scene.postures()["sitting"] == pytest.approx((4.9 - 0.2) + (14.9 - 10.0), abs=0.01)
    ended = next(e for e in scene.events if e.kind == "coverage_ended")
    assert ended.detail == {"reason": "no_frames"}


def test_after_a_long_gap_everyone_is_new():
    scene = Scene()
    scene.play(0, 5, lambda t: [sitting(100)])
    scene.play(5 + rooms.KEEP_GAP + 10, 60, lambda t: [sitting(100)])
    scene.check()
    [before] = scene.segments(1)
    assert before.ended_by == "coverage" and before.ended_at == 4900
    assert scene.segments(2)


def test_someone_who_moved_while_the_camera_was_off_is_a_new_segment():
    scene = Scene()
    scene.play(0, 5, lambda t: [sitting(100)])
    scene.keep(scene.room.camera("paused"))
    scene.play(10, 15, lambda t: [sitting(150)])
    scene.check()
    first, second = scene.segments(1)
    assert first.ended_by == "moved_during_gap" and second.started_at == 10000


def test_scenario_e_the_owner_names_corrects_and_clears():
    scene = Scene(faces=True)
    scene.play(0, 5, lambda t: [(sitting(100), STRANGER_FACE)])
    [segment] = scene.segments(1)
    assert scene.views[4.9]["tracks"][0]["identity"]["status"] == STRANGER
    scene.keep(scene.room.assign(segment.id, 1))
    scene.play(5, 10, lambda t: [(sitting(100), STRANGER_FACE)])  # faces don't overrule it
    assert scene.stored(Segment)[segment.id].person_id == 1
    scene.keep(scene.room.assign(segment.id, 2))
    scene.keep(scene.room.assign(segment.id, None))
    stored = scene.stored(Segment)[segment.id]
    assert (stored.person_id, stored.source, stored.status) == (None, MANUAL, CLEARED)
    kinds = [e.kind for e in scene.events if e.kind.startswith("identity")]
    assert kinds == ["identity_assigned", "identity_corrected", "identity_cleared"]
    corrected = next(e for e in scene.events if e.kind == "identity_corrected")
    assert (corrected.person_id, corrected.previous_person_id) == (2, 1)
    assert scene.room.assign("not live", 1) is None


def test_giving_someone_to_one_person_takes_them_from_another():
    scene = Scene()
    scene.play(0, 3, lambda t: [sitting(60), sitting(450)])
    first, second = scene.segments(1)[0], scene.segments(2)[0]
    scene.keep(scene.room.assign(first.id, 3))
    scene.keep(scene.room.assign(second.id, 3))
    stored = scene.stored(Segment)
    assert stored[first.id].person_id is None and stored[second.id].status == ASSIGNED
    scene.check()


def test_one_look_is_not_enough_to_name_someone():
    scene = Scene(faces=True)
    scene.play(0, 0.6, lambda t: [(sitting(100), 1)])
    scene.play(0.6, 5, lambda t: [sitting(100)])  # then the face is turned away
    [segment] = scene.segments(1)
    assert segment.person_id is None and segment.status == UNIDENTIFIED


def test_faces_name_someone_after_several_looks():
    scene = Scene(faces=True)
    scene.play(0, 3, lambda t: [(sitting(100), 1)])
    [segment] = scene.segments(1)
    assert (segment.person_id, segment.status) == (1, RECOGNISED)
    recognised = next(e for e in scene.events if e.kind == "identity_recognised")
    assert recognised.person_id == 1
    assert scene.faces.looked < 3 * 10  # not every frame


def test_faces_of_two_people_name_nobody():
    scene = Scene(faces=True)
    scene.play(0, 5, lambda t: [(sitting(100), 1 if round(t * 2) % 2 else 2)])
    [segment] = scene.segments(1)
    assert segment.person_id is None and segment.status == AMBIGUOUS


def test_one_person_is_never_two_people_at_once():
    scene = Scene(faces=True)
    scene.play(0, 5, lambda t: [(sitting(60), 1), (sitting(450), 1)])
    named = [s for s in scene.stored(Segment).values() if s.person_id == 1]
    assert len(named) == 1
    statuses = {s.status for s in scene.stored(Segment).values()}
    assert statuses == {RECOGNISED, AMBIGUOUS}
    scene.check()


def test_faces_never_name_someone_for_a_time_they_were_someone_else():
    """Sam sits on the left and is recognised; another person, face hidden, sits on the right.
    Sam leaves; then the right-hand person shows Sam's face (a photo, a twin, a wrong match).
    Only the time after Sam's own segment ended can be Sam."""
    scene = Scene(faces=True)
    scene.play(0, 6, lambda t: [(sitting(60), 1), sitting(450)])
    scene.play(6, 15, lambda t: [(sitting(450), 1)])
    scene.close()
    scene.check()
    [left] = scene.segments(1)
    assert left.person_id == 1
    right = scene.segments(2)
    assert right[0].person_id is None and right[0].ended_by == "identity_overlap"
    assert right[0].ended_at >= left.ended_at
    assert right[-1].person_id == 1 and right[-1].started_at >= left.ended_at


def test_a_recognised_track_showing_someone_else_is_split():
    scene = Scene(faces=True)
    scene.play(0, 3, lambda t: [(sitting(100), 1)])
    scene.play(3, 12, lambda t: [(sitting(100), 2)])  # the tracker has moved to someone else
    scene.check()
    first, second = scene.segments(1)
    assert first.person_id == 1 and first.ended_by == "identity_conflict"
    assert second.person_id == 2
    assert first.ended_at <= 4000  # from the first look at the other person, not later


def test_nobody_is_recognised_without_enrolled_faces():
    scene = Scene(faces=True, gallery={})
    scene.play(0, 3, lambda t: [(sitting(100), 1)])
    assert scene.views[2.9]["room"]["recognition"] == "nobody_enrolled"
    assert scene.segments(1)[0].person_id is None


def test_a_deleted_person_is_forgotten():
    scene = Scene(faces=True)
    scene.play(0, 3, lambda t: [(sitting(100), 1)])
    [named] = scene.segments(1)
    scene.gallery.pop(1)
    written = len(scene.records)
    scene.keep(scene.room.forget_person(1))
    scene.play(3, 6, lambda t: [(sitting(100), 1)])
    scene.close()
    assert named.id not in scene.room.live_segments()
    later = scene.records[written:]
    assert later and all(getattr(r, "person_id", None) != 1 for r in later)
    assert all(getattr(r, "segment_id", None) != named.id for r in later)
    assert all(getattr(r, "id", None) != named.id for r in later)


def test_votes_for_a_deleted_person_are_dropped():
    scene = Scene(faces=True)
    scene.play(0, 0.9, lambda t: [(sitting(100), 1)])  # two looks: not yet named
    scene.gallery.pop(1)
    scene.keep(scene.room.forget_person(1))
    scene.gallery[1] = GALLERY[1]  # someone new who happens to show the same face
    scene.play(0.9, 1.5, lambda t: [(sitting(100), 1)])  # one more look
    assert all(s.person_id is None for s in scene.stored(Segment).values())


def test_what_is_going_on_can_be_counted_before_it_is_saved():
    scene = Scene()
    scene.play(0, 4, lambda t: [sitting(100)])
    intervals, room = scene.room.ongoing()
    [(interval, person_id)] = intervals
    assert person_id is None and interval.posture == "sitting"
    assert interval.ended_at == 3900 and interval.started_at < 1000
    assert room.state == OCCUPIED and room.ended_at == 3900
    assert scene.room.occupancy == OCCUPIED
    assert all(i.id != interval.id for i in scene.stored(Interval).values())  # not yet saved


def test_someone_vanishing_beside_another_makes_both_uncertain():
    def people(t):
        found = [sitting(100)]
        if not 5 <= t < 7:
            found.append(sitting(180))  # beside, not overlapping much
        return found

    scene = Scene()
    scene.play(0, 10, people)
    scene.check()
    first, second = scene.segments(1)
    assert first.ended_by == "beside_hidden" and first.ended_at == 4900
    hidden = scene.segments(2)
    assert [s.ended_by for s in hidden[:-1]] == ["was_hidden"]


def test_a_track_back_at_once_but_elsewhere_after_vanishing_beside_someone_starts_afresh():
    # Two people overlapping: one vanishes for 0.3 s and their track comes back on a box half
    # its width away. It may be the other person now, so their history isn't carried.
    def people(t):
        found = [standing(100)]
        if t < 5:
            found.append(standing(130))
        elif t >= 5.3:
            found.append(standing(160))
        return found

    scene = Scene()
    scene.play(0, 8, people)
    scene.check()
    assert [s.ended_by for s in scene.segments(2)[:-1]] == ["was_hidden"]


def test_a_track_back_at_once_where_it_vanished_keeps_its_history():
    def people(t):
        return [standing(100)] + ([] if 5 <= t < 5.3 else [standing(130)])

    scene = Scene()
    scene.play(0, 8, people)
    scene.check()
    assert len(scene.segments(2)) == 1


def test_vanishing_beside_someone_is_judged_by_where_they_were_seen():
    # Moving away when lost, they are expected further on, no longer beside the other: but
    # beside them is where they vanished, and either may be who is seen next.
    def people(t):
        found = [standing(100)]
        if t < 5:
            found.append(standing(135 if t < 4.7 else round(135 + (t - 4.6) * 30)))
        elif t >= 7:
            found.append(standing(170))
        return found

    scene = Scene()
    scene.play(0, 10, people)
    scene.check()
    assert [s.ended_by for s in scene.segments(1)[:-1]] == ["beside_hidden"]
    assert [s.ended_by for s in scene.segments(2)[:-1]] == ["was_hidden"]


def through_a_door(away):
    """Someone recognised walks up to a door, opens it and goes through; another comes out
    after `away` seconds."""

    def people(t):
        if t < 9:
            return [(standing(round(max(300 - max(t - 4, 0) * 50, 100))), 1)]
        return [(standing(round(100 + (t - 9 - away) * 50)), None)] if t >= 9 + away else []

    return people


def test_someone_else_coming_through_the_door_does_not_take_the_name():
    scene = Scene(faces=True)
    scene.play(0, 15, through_a_door(3))
    scene.check()
    named, *later = [s for s in scene.stored(Segment).values()]
    assert named.person_id == 1 and named.ended_at == 8900  # when they were last seen
    assert later and all(s.person_id is None for s in later)
    assert scene.views[14.9]["tracks"][0]["identity"]["person_id"] is None


def test_someone_sitting_still_and_missed_for_a_while_keeps_their_name():
    scene = Scene(faces=True)
    scene.play(0, 14, lambda t: [] if 5 <= t < 8 else [(sitting(100), 1 if t < 5 else None)])
    scene.check()
    (only,) = scene.segments(1)
    assert only.person_id == 1 and only.ended_at is None


@pytest.mark.parametrize("away", [0.6, 1.0, 1.9])
def test_a_face_that_does_not_match_takes_the_name_away_after_a_short_absence(away):
    """Too short to be sure they left: the face of whoever came back decides."""
    before = through_a_door(away)
    scene = Scene(faces=True)
    scene.play(0, 15, lambda t: [(b, STRANGER_FACE if t >= 9 else f) for b, f in before(t)])
    scene.check()
    named, *later = scene.stored(Segment).values()
    assert named.person_id == 1 and named.ended_by == "not_recognised"
    assert named.ended_at <= 9000 + away * 1000 + 100  # from when they came, not when noticed
    assert later and all(s.person_id is None for s in later)
    assert scene.views[14.9]["tracks"][0]["identity"]["status"] == STRANGER


def test_whoever_takes_the_seat_of_someone_named_does_not_take_the_name():
    def people(t):
        if t < 8:
            return [(sitting(100), 1)]
        return [(sitting(110), STRANGER_FACE)] if t >= 12 else []

    scene = Scene(faces=True)
    scene.play(0, 20, people)
    scene.check()
    assert scene.views[19.9]["tracks"][0]["identity"]["person_id"] is None
    (named,) = [s for s in scene.stored(Segment).values() if s.person_id == 1]
    assert named.ended_at <= 12_100


def test_someone_standing_where_another_stood_before_the_camera_stopped_is_new():
    scene = Scene(faces=True)
    scene.play(0, 10, lambda t: [(standing(100), 1)])
    scene.play(30, 40, lambda t: [(standing(110), None)])  # 20 seconds without pictures
    scene.check()
    named, *later = scene.stored(Segment).values()
    assert named.person_id == 1 and named.ended_at == 9900
    assert later and all(s.person_id is None for s in later)


def test_a_poor_look_or_two_after_a_short_absence_does_not_cost_the_name():
    def people(t):
        if 8 <= t < 9:
            return []
        return [(standing(100), STRANGER_FACE if 9 <= t < 10 else 1)]

    scene = Scene(faces=True)
    scene.play(0, 20, people)
    scene.check()
    (only,) = scene.segments(1)
    assert only.person_id == 1 and only.ended_at is None


def test_a_slow_computer_does_not_make_everyone_look_as_if_they_had_left():
    """Frames further apart than a short absence, with someone in every one of them."""
    scene = Scene(faces=True)
    scene.play(0, 60, lambda t: [(standing(100), 1)], fps=1)
    before = scene.faces.looked
    scene.play(60, 120, lambda t: [(standing(100), 1)], fps=1)
    (only,) = scene.segments(1)
    assert only.person_id == 1 and only.ended_at is None
    assert scene.faces.looked - before <= 31  # every 2 seconds, not at every frame
    scene.play(121.5, 130, lambda t: [(standing(100), 1)], fps=1)  # a hiccup is no absence
    assert len(scene.segments(1)) == 1


def test_someone_appearing_beside_another_makes_them_uncertain():
    scene = Scene()
    scene.play(0, 10, lambda t: [sitting(100)] + ([sitting(180)] if t >= 5 else []))
    first, second = scene.segments(1)
    assert first.ended_by == "appeared_beside" and first.ended_at == 5000


def test_a_missed_detection_does_not_empty_the_room():
    scene = Scene()
    scene.play(0, 10, lambda t: [] if t in (3.0, 6.0, 6.1) else [sitting(100)])
    assert {v["room"]["occupancy"] for t, v in scene.views.items() if t >= 0.4} == {OCCUPIED}
    scene.close()
    assert len(scene.segments(1)) == 1
    assert scene.postures()["sitting"] == pytest.approx(9.9 - 0.2, abs=0.01)  # misses bridged


def test_a_single_wrong_box_does_not_occupy_an_empty_room():
    scene = Scene()
    scene.play(0, 10, lambda t: [sitting(300)] if t == 7.0 else [])
    assert [e.kind for e in scene.events] == ["monitoring_started", "room_empty"]


def test_open_intervals_are_saved_now_and_then():
    scene = Scene()
    scene.play(0, 25, lambda t: [sitting(100)])
    saves = [r.ended_at for r in scene.records if isinstance(r, Interval)][1:]  # after unknown
    assert 9_900 <= saves[0] <= 10_000 and 19_900 <= saves[1] <= 20_000


def test_skeletons_are_sent_only_when_asked_for():
    scene = Scene()
    scene.play(0, 2, lambda t: [standing(100)])
    assert scene.views[1.9]["tracks"][0]["pose"].keys() == {"available", "age"}
    scene.play(2, 3, lambda t: [standing(100)], skeleton=True)
    points = scene.views[2.9]["tracks"][0]["pose"]["points"]
    assert len(points) == 33 and len(points[11]) == 3


def test_a_turning_camera_is_not_someone_walking():
    def picture(t):
        return np.roll(PICTURE, round(100 * t), axis=1)

    scene = Scene(picture=picture)
    scene.play(0, 4, lambda t: [standing(100 + 100 * t)])  # moves only with the picture
    scene.close()
    assert "walking" not in scene.postures()
    moving = Scene()
    moving.play(0, 4, lambda t: [standing(100 + 100 * t)])
    moving.close()
    assert moving.postures()["walking"] > 2.5


def test_a_pan_is_measured_in_full_past_someone_on_a_soft_picture():
    # A soft picture, like a room's walls, with someone masked out: phase correlation read
    # this 2 pixels a frame as 0.3.
    soft = cv2.GaussianBlur(PICTURE, (0, 0), 8)
    scene = Scene(picture=lambda t: np.roll(soft, round(20 * t), axis=1))
    scene.play(0, 3, lambda t: [standing(100 + 20 * t)])
    assert scene.room._camera[0] == pytest.approx(58, abs=3)  # 29 frames of 2 pixels
    assert abs(scene.room._camera[1]) < 1


def test_someone_crossing_a_plain_room_is_not_taken_for_the_camera_moving():
    # The person is the only texture in the picture: measured on the whole picture, the camera
    # would seem to move with them, and their walking would be taken away.
    def picture(t):
        frame = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
        x1, y1, x2, y2 = map(round, standing(100 + 100 * t))
        frame[y1:y2, x1:x2] = PICTURE[y1:y2, : x2 - x1]
        return frame

    scene = Scene(picture=picture)
    scene.play(0, 4, lambda t: [standing(100 + 100 * t)])
    scene.close()
    assert scene.postures()["walking"] > 2.5


def test_doorway_arrival_and_departure():
    door = Doorway((0.0, 0.1, 0.15, 0.95))

    def people(t):
        if 2 <= t < 5:
            return [standing(10 + 100 * (t - 2))]  # in through the door
        if 5 <= t < 15:
            return [sitting(310)]
        if 15 <= t < 18:
            return [standing(310 - 100 * (t - 15))]  # and out again
        return []

    scene = Scene(doorway=door)
    scene.play(0, 25, people)
    entered = [e for e in scene.events if e.kind == "person_entered"]
    exited = [e for e in scene.events if e.kind == "person_exited"]
    assert [e.at for e in entered] == [2000] and entered[0].detail == {"experimental": True}
    assert [e.at for e in exited] == [17900]


def test_someone_already_in_the_doorway_did_not_arrive():
    scene = Scene(doorway=Doorway((0.0, 0.1, 0.15, 0.95)))
    scene.play(0, 6, lambda t: [standing(10 + 60 * t)])
    assert "person_entered" not in scene.kinds()


def test_walking_past_a_doorway_is_not_leaving():
    scene = Scene(doorway=Doorway((0.0, 0.1, 0.15, 0.95)))
    scene.play(0, 10, lambda t: [standing(300 - 60 * t if t < 5 else 60 * t - 300)])
    assert "person_exited" not in scene.kinds() and "person_left" not in scene.kinds()


def test_closing_ends_everything_at_the_last_frame():
    scene = Scene()
    scene.play(0, 5, lambda t: [sitting(100)])
    scene.keep(scene.room.close())
    scene.check()
    [segment] = scene.segments(1)
    assert segment.ended_at == 4900 and segment.ended_by == "stopped"
    assert scene.kinds()[-1] == "monitoring_stopped"
    assert scene.poses.released == [("session", 1)]
    states = sorted(scene.stored(RoomInterval).values(), key=lambda r: r.started_at)
    assert states[-1].ended_at == 4900


def test_video_times_need_not_be_wall_clock_times():
    scene = Scene()
    scene.play(0, 3, lambda t: [sitting(100)])
    assert scene.segments(1)[0].started_at == 0  # a video's first frame is at 0 ms


def test_events_say_nothing_about_faces():
    scene = Scene(faces=True)
    scene.play(0, 3, lambda t: [(sitting(100), 1)])
    for event in scene.events:
        assert set(event.detail) <= {"reason", "from", "to", "experimental", "segment"}
    assert all(not isinstance(r, np.ndarray) for e in scene.events for r in e.to_dict().values())


def test_two_people_merged_into_one_box_are_still_overlapping():
    # They stand together, then the detector sees one box where there are two, and that box
    # shows the face of the one no longer found, not yet named: the box may be either of them.
    def people(t):
        if t < 3:
            return [(standing(100), 1), (standing(400), None)]
        if t < 4:
            return [(standing(300), None), (standing(320), None)]
        return [(standing(310), 2)]

    scene = Scene(faces=True)
    scene.play(0, 8, people)
    scene.check()
    later = [s for s in scene.stored(Segment).values() if s.started_at >= 3000]
    assert later and all(s.person_id is None for s in later)


def test_someone_overlapping_stays_unnamed_whatever_else_happens():
    a, b, c = (100, 50, 200, 300), (140, 50, 240, 300), (60, 40, 130, 290)
    scene = Scene(faces=True)
    scene.play(0, 6, lambda t: [(a, 1), (b, 2)] + ([(c, 3)] if t >= 2 else []))
    scene.check()
    assert "appeared_beside" in [s.ended_by for s in scene.segments(1)]
    for track in (1, 2):
        assert all(s.person_id is None for s in scene.segments(track))
    since = [s for s in scene.segments(1) if s.started_at >= 2000]  # after the one beside came
    assert since and not any(s.reliable for s in since)


def test_someone_vanishing_beside_another_just_before_a_pause_still_counts():
    def people(t):
        found = [sitting(100)]
        if not 4.8 <= t < 21:
            found.append(sitting(180))
        return found

    scene = Scene()
    scene.play(0, 5, people)
    scene.keep(scene.room.camera("paused"))
    scene.play(20, 25, people)
    scene.close()
    scene.check()
    assert "beside_hidden" in [s.ended_by for s in scene.segments(1)]
    assert "was_hidden" in [s.ended_by for s in scene.segments(2)]


def test_someone_who_moved_during_a_gap_was_who_they_were_until_last_seen():
    scene = Scene(faces=True)
    scene.play(0, 10, lambda t: [(sitting(100), 1)])
    scene.keep(scene.room.camera("paused"))
    scene.play(20, 25, lambda t: [sitting(170)])
    scene.close()
    scene.check()
    before, after = scene.segments(1)
    assert before.person_id == 1 and before.ended_by == "moved_during_gap"
    assert before.ended_at == 9900 and after.started_at == 20000 and after.person_id is None


def test_someone_out_of_sight_has_no_pose_and_no_negative_time():
    scene = Scene(faces=True)
    scene.play(0, 3, lambda t: [(sitting(100), 1)], skeleton=True)
    scene.play(3, 3.5, skeleton=True)
    scene.keep(scene.room.forget_person(1))
    scene.play(3.5, 4, skeleton=True)
    [track] = scene.views[3.9]["tracks"]
    assert not track["observed"] and track["pose"] == {"available": False}
    assert track["posture"]["seconds"] >= 0


# Verification: a confirmed track counts as a person only once it has shown it is one


def test_a_coat_scored_as_a_person_for_a_moment_is_never_counted():
    # Weak boxes on a hanging coat throughout, scored above the threshold for three frames, as
    # on GMDCSA24 subject 2's door. It never moves.
    coat = standing(500)
    reported = lambda t: 3.0 <= t < 3.3  # noqa: E731
    scene = Scene()
    scene.play(
        0, 20, lambda t: [coat] if reported(t) else [], weak=lambda t: [] if reported(t) else [coat]
    )
    scene.close()
    assert not scene.stored(Segment) and not scene.stored(Interval)
    assert scene.kinds() == [
        "monitoring_started",
        "room_empty",
        "coverage_ended",
        "monitoring_stopped",
    ]
    assert all(v["tracks"] == [] for v in scene.views.values())
    assert scene.views[5.0]["candidates"][0]["track_id"] == 1
    assert scene.views[5.0]["room"]["unverified"] == 1
    # A candidate holds the room's state uncertain for a while, then it is taken for a thing
    assert scene.views[12.0]["room"]["occupancy"] == UNCERTAIN
    assert scene.views[13.5]["room"]["occupancy"] == EMPTY
    assert scene.poses.released == [("session", 1)]


def test_someone_walking_in_is_shown_as_soon_as_they_move():
    scene = Scene()
    scene.play(0, 3, lambda t: [standing(50 + 150 * t)])
    shown = min(t for t, v in scene.views.items() if v["tracks"])
    assert shown <= 0.7  # confirmed at 0.2 s, then 0.3 of their height
    scene.close()
    [segment] = scene.segments(1)
    assert segment.started_at == 0


def test_someone_sitting_still_is_counted_from_when_first_seen_once_shown():
    scene = Scene()
    scene.play(0, 5, lambda t: [sitting(100)])
    assert min(t for t, v in scene.views.items() if v["tracks"]) == 0.4  # detected confidently
    assert scene.views[0.3]["candidates"] and not scene.views[0.4]["candidates"]
    scene.close()
    scene.check()
    [segment] = scene.segments(1)
    assert segment.started_at == 0
    assert [e.at for e in scene.events if e.kind == "person_observed"] == [0]
    assert scene.postures()["sitting"] == pytest.approx(4.9 - 0.2, abs=0.01)
    assert scene.kinds()[:3] == ["monitoring_started", "person_observed", "room_occupied"]


def test_a_box_kept_up_by_weak_boxes_alone_is_not_shown_to_be_a_person():
    # Reported for its first 0.3 s, then only weakly, then gone: never detected confidently for
    # long enough, and it never moved.
    box = sitting(300)
    scene = Scene()
    scene.play(
        0, 8, lambda t: [box] if t < 0.3 else [], weak=lambda t: [box] if 0.3 <= t < 4 else []
    )
    scene.close()
    assert not scene.stored(Segment)
    assert all(not v["tracks"] for v in scene.views.values())


def test_someone_still_but_moving_their_arms_is_shown_once_the_picture_changes():
    # Detected only moderately well, as people often are at a distance, and keeping still: the
    # picture inside the box changing is what shows a body there.
    box = sitting(300)

    def picture(t):
        if t < 2:
            return PICTURE
        changed = PICTURE.copy()
        changed[150:230, 380:420] = 255  # an arm raised, inside the box
        return changed

    scene = Scene(picture=picture)
    scene.play(0, 4, lambda t: [box], confidence=0.6)
    assert not scene.views[1.9]["tracks"] and scene.views[1.9]["candidates"]
    assert scene.views[2.0]["tracks"][0]["verified_by"] == "changed"
    scene.close()
    [segment] = scene.segments(1)
    assert segment.started_at == 0  # counted from when first seen


def test_a_still_thing_detected_moderately_is_never_counted():
    scene = Scene()
    scene.play(0, 15, lambda t: [sitting(300)], confidence=0.6)
    scene.close()
    assert not scene.stored(Segment)
    assert scene.views[14.9]["candidates"][0]["seconds"] == pytest.approx(14.9)
    assert scene.views[14.9]["room"]["occupancy"] == EMPTY  # taken for a thing after a while


def test_a_thing_that_later_moves_is_followed_from_then():
    # Sitting perfectly still, detected moderately, for longer than a candidate gets: taken for
    # a thing, nothing kept. Then they get up and walk: followed from then on, not before.
    def people(t):
        return [sitting(300)] if t < 14 else [standing(300 + 80 * (t - 14))]

    scene = Scene()
    scene.play(0, 18, people, confidence=0.6)
    scene.close()
    scene.check()
    assert scene.views[12.0]["candidates"] and not scene.views[12.0]["tracks"]
    [segment] = scene.segments(1)
    assert 14_000 <= segment.started_at <= 14_500
    assert scene.views[17.0]["tracks"][0]["verified_by"] == "moved"
    assert sum(scene.postures().values()) < 4.0


def test_someone_asleep_and_still_is_counted_by_their_face():
    # Lying still, detected only moderately: neither moving nor confident, but a face shows.
    lying = (100, 300, 400, 380)
    scene = Scene(faces=True)
    scene.play(0, 3, lambda t: [(lying, STRANGER_FACE)], confidence=0.6)
    scene.close()
    scene.check()
    [track] = scene.views[2.0]["tracks"]
    assert track["verified_by"] == "face"
    [segment] = scene.segments(1)
    assert segment.started_at <= 600  # counted from soon after first seen


def test_clothes_whose_box_flickers_in_size_are_not_counted():
    # A coat on a hook: its box keeps jumping between the whole coat and its lower half, with
    # the bottom where it was. Flicker, not someone standing up or sitting down.
    def coat(t):
        return [(500, 40, 560, 300)] if round(t * 10) % 2 else [(500, 170, 560, 300)]

    scene = Scene()
    scene.play(0, 12, coat, confidence=0.5)
    scene.close()
    assert not scene.views[11.0]["tracks"]
    assert scene.segments(1) == []


def test_sitting_down_at_a_table_that_hides_the_legs():
    # Standing at the table, legs seen; then sitting down behind it: the box's top drops and no
    # leg is seen again. On the way down, poses still read standing (as on real footage), each
    # box a little shorter: where they stood must not follow the box down.
    def poses(image, key, box, time_ms, others=()):
        t = time_ms / 1000
        return skeleton(box, "standing", t, legs=t < 5.6, knees=t < 5.6)

    def people(t):
        if t < 5:
            return [standing(300)]
        if t < 5.6:  # on the way down: 220, 200 and 180 pixels tall
            top = 80 + 20 * int((t - 5) / 0.2)
            return [(298, top, 362, 300)]
        return [(294, 150, 366, 300)]  # seated, legs behind the table

    scene = Scene()
    scene.poses.estimate = poses
    scene.play(0, 15, people)
    scene.close()
    scene.check()
    assert scene.views[14.0]["tracks"][0]["posture"]["state"] == "sitting"
    assert scene.postures()["sitting"] == pytest.approx(15 - 5.6, abs=0.8)
    # Someone who never stood in view, legs hidden, is still unknown rather than guessed
    scene = Scene()
    scene.poses.estimate = lambda image, key, box, time_ms, others=(): skeleton(
        box, "standing", time_ms / 1000, legs=False, knees=False
    )
    scene.play(0, 10, lambda t: [(294, 150, 366, 300)])
    scene.close()
    assert scene.views[9.0]["tracks"][0]["posture"]["state"] == "unknown"


def test_a_saved_interval_cut_to_nothing_is_corrected(monkeypatch):
    # What is still going on is saved now and then. Here someone sits down just as someone else
    # appears beside them: their segment is split, the new standing interval is saved, then the
    # sitting it turns out to be is dated from the split, leaving the standing interval empty.
    # The saved copy must be corrected, or two postures overlap in the history.
    monkeypatch.setattr(rooms, "CHECKPOINT", 0.05)  # save at every frame

    def people(t):
        found = [standing(100) if t < 5 else sitting(100)]
        if t >= 5:
            found.append(sitting(180))
        return found

    scene = Scene()
    scene.play(0, 10, people)
    scene.close()
    scene.check()
    assert "appeared_beside" in [s.ended_by for s in scene.segments(1)]


# Phase 9B: recognised again, and who someone probably is by their clothes

RED, BLUE = (40, 40, 200), (190, 90, 30)


def dressed(*people):
    """The room's picture with people in it. `people` are (box at time t, colour of clothes)."""

    def picture(t):
        image = PICTURE.copy()
        for where, colour in people:
            box = where(t)
            if box is not None:
                x1, y1, x2, y2 = (round(v) for v in box)
                image[max(0, y1) : y2, max(0, x1) : x2] = colour
        return image

    return picture


def likely(view, track_id):
    [track] = [t for t in view["tracks"] if t["track_id"] == track_id]
    found = track["identity"]["likely"]
    return found and found["person_id"]


def cross(t):
    """Two people stand apart for 4 s, pass each other, and stand apart again from 7 s."""
    moved = 110 * min(max(t - 4, 0), 3)
    return standing(100 + moved), standing(430 - moved)


def crossing(colours, faces=lambda t: (None, None)):
    first, second = colours
    scene = Scene(
        faces=True,
        picture=dressed((lambda t: cross(t)[0], first), (lambda t: cross(t)[1], second)),
    )
    scene.play(0, 12, lambda t: list(zip(cross(t), faces(t), strict=True)))
    return scene


def test_people_who_crossed_are_probably_who_is_dressed_like_them():
    """Each is recognised, then they cross with their faces turned away."""
    scene = crossing((RED, BLUE), lambda t: (1, 2) if t < 3 else (None, None))
    before, after = scene.views[3.5], scene.views[11.9]
    assert {t["identity"]["person_id"] for t in before["tracks"]} == {1, 2}
    who = {t["identity"]["likely"]["person_id"]: t["bbox"][0] for t in after["tracks"]}
    assert who[1] > 400 and who[2] < 130  # they changed places
    assert all(t["identity"]["person_id"] is None for t in after["tracks"])
    scene.close()
    scene.check()
    late = [s for s in scene.stored(Segment).values() if s.started_at > 5000]
    assert late and all(s.person_id is None for s in late)  # the history doesn't guess


def test_nobody_is_their_own_rival():
    """They cross before anyone is recognised, are recognised, and cross back."""

    def there_and_back(t):
        moved = 110 * min(max(t - 2, 0), 3) - 110 * min(max(t - 9, 0), 3)
        return standing(100 + moved), standing(430 - moved)

    def faces(t):
        return (1, 2) if 6 < t < 8 else (None, None)

    scene = Scene(
        faces=True,
        picture=dressed(
            (lambda t: there_and_back(t)[0], RED), (lambda t: there_and_back(t)[1], BLUE)
        ),
    )
    scene.play(0, 14, lambda t: list(zip(there_and_back(t), faces(t), strict=True)))
    assert {t["identity"]["person_id"] for t in scene.views[8.5]["tracks"]} == {1, 2}
    who = {t["identity"]["likely"]["person_id"]: t["bbox"][0] for t in scene.views[13.9]["tracks"]}
    assert who[1] < 130 and who[2] > 400


def test_people_dressed_alike_who_crossed_stay_nobody():
    scene = crossing((RED, RED), lambda t: (1, 2) if t < 3 else (None, None))
    assert all(t["identity"]["likely"] is None for t in scene.views[11.9]["tracks"])


def test_someone_unknown_who_crosses_does_not_take_a_name():
    """Only the one in red was ever recognised."""
    scene = crossing((RED, BLUE), lambda t: (1, None) if t < 3 else (None, None))
    found = {t["bbox"][0] > 300: t["identity"]["likely"] for t in scene.views[11.9]["tracks"]}
    assert found[True]["person_id"] == 1 and found[False] is None


def test_a_face_settles_who_someone_probably_is():
    scene = crossing((RED, BLUE), lambda t: (1, 2) if t < 3 else (1, 2) if t > 9 else (None, None))
    assert any(t["identity"]["likely"] for t in scene.views[8.9]["tracks"])
    after = scene.views[11.9]["tracks"]
    assert {t["bbox"][0] > 300: t["identity"]["person_id"] for t in after} == {True: 1, False: 2}
    assert all(t["identity"]["likely"] is None for t in after)
    scene.check()


def test_a_strangers_face_takes_a_probable_name_away():
    scene = crossing(
        (RED, BLUE),
        lambda t: (1, 2) if t < 3 else (STRANGER_FACE, None) if t > 9 else (None, None),
    )
    [red] = [t for t in scene.views[8.9]["tracks"] if t["bbox"][0] > 300]
    assert red["identity"]["likely"]["person_id"] == 1
    [red] = [t for t in scene.views[11.9]["tracks"] if t["bbox"][0] > 300]
    assert red["identity"]["likely"] is None and red["identity"]["status"] == STRANGER


def test_a_probable_name_does_not_last_without_a_face(monkeypatch):
    monkeypatch.setattr(rooms, "LIKELY_WITHIN", 5.0)
    monkeypatch.setattr(rooms, "LIKELY_FOR", 5.0)
    scene = crossing((RED, BLUE), lambda t: (1, 2) if t < 3 else (None, None))
    assert any(t["identity"]["likely"] for t in scene.views[8.9]["tracks"])
    assert not any(t["identity"]["likely"] for t in scene.views[11.9]["tracks"])


def test_someone_deleted_is_not_probably_anyone():
    scene = crossing((RED, BLUE), lambda t: (1, 2) if t < 3 else (None, None))
    scene.gallery.pop(1)
    scene.keep(scene.room.forget_person(1))
    scene.play(12, 13, lambda t: list(cross(t)))
    assert {likely(scene.views[12.9], t["track_id"]) for t in scene.views[12.9]["tracks"]} == {
        None,
        2,
    }


def test_someone_who_leaves_and_comes_back_is_recognised_again():
    scene = Scene(faces=True)
    scene.play(0, 5, lambda t: [(sitting(100), 1)])
    scene.play(5, 20)
    scene.play(20, 25, lambda t: [(standing(500), 1)])
    scene.close()
    scene.check()
    named = [s for s in scene.stored(Segment).values() if s.person_id == 1]
    assert [s.started_at for s in named] == [0, 20_000]
    assert named[0].ended_by == "left_view"


def test_how_sure_a_name_is_and_when_the_face_was_last_seen():
    scene = Scene(faces=True)
    scene.play(0, 3, lambda t: [(sitting(100), 1)])
    scene.play(3, 5, lambda t: [sitting(100)])
    [track] = scene.views[4.9]["tracks"]
    assert track["identity"]["confidence"] == 1.0 and track["identity"]["alike"] == 1.0
    assert 1000 <= track["identity"]["face_seen"] < 3000


def test_faces_that_are_not_clear_do_not_make_a_stranger():
    """0.35 alike to someone enrolled: more than strangers are, less than a match."""
    vague = 0.35 * EMBEDDINGS[1] + np.sqrt(1 - 0.35**2) * EMBEDDINGS[9]
    scene = Scene(faces=True)
    scene.faces.embed = lambda image, face: vague
    scene.play(0, 6, lambda t: [(sitting(100), 1)])
    [segment] = scene.segments(1)
    assert segment.person_id is None and segment.status == UNIDENTIFIED


@pytest.mark.parametrize(("away", "expected"), [(3, 1), (8, None)])
def test_clothes_only_bridge_a_moment_out_of_sight(away, expected):
    """Someone in red goes out of sight and someone in red appears elsewhere, their face hidden.
    After a moment that is probably them. After longer they have left, and it could be anyone."""

    def where(t):
        return standing(100) if t < 5 else standing(450) if t >= 5 + away else None

    scene = Scene(faces=True, picture=dressed((where, RED)))
    scene.play(0, 20, lambda t: [(where(t), 1 if t < 5 else None)] if where(t) else [])
    [track] = scene.views[19.9]["tracks"]
    assert track["identity"]["person_id"] is None
    assert likely(scene.views[19.9], track["track_id"]) == expected


def test_someone_dressed_only_somewhat_alike_who_appears_is_not_them():
    """In red like the one who just went out of sight, but with blue trousers."""

    def where(t):
        return standing(100) if t < 5 else None

    def legs(t):
        if t < 8:
            return None
        x1, y1, x2, y2 = standing(450)
        return (x1, y1 + 0.5 * (y2 - y1), x2, y2)

    def newcomer(t):
        return standing(450) if t >= 8 else None

    scene = Scene(faces=True, picture=dressed((where, RED), (newcomer, RED), (legs, BLUE)))
    scene.play(
        0,
        20,
        lambda t: [(standing(100), 1)] if t < 5 else [(standing(450), None)] if t >= 8 else [],
    )
    [track] = scene.views[19.9]["tracks"]
    assert track["identity"]["likely"] is None
