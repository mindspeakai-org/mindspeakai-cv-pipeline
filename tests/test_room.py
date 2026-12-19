"""The room's people, postures, identities and history, on scripted scenes.

These are controlled simulations: boxes and faces are made up, and a stand-in pose reader draws
a skeleton for whatever posture a box's shape suggests. HUMAN_INTELLIGENCE.md has the results on
real recordings.
"""

from collections import Counter, defaultdict

import numpy as np
import pytest
from human import skeleton

from cvpipeline import room as rooms
from cvpipeline.faces import Face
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

    def embed(self, image, face):
        return EMBEDDINGS[int(face.raw[0])]


GALLERY = {person: EMBEDDINGS[person][None] for person in (1, 2, 3)}


def observation(t, people=(), objects=(), weak=()):
    return Observation(
        camera_id="room",
        frame_id=0,
        timestamp_ms=round(t * 1000),
        source="video",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        people=[Detection(0, "person", tuple(map(round, b)), 0.9) for b in people],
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

    def play(self, start, end, people=lambda t: [], fps=10, objects=(), skeleton=False):
        """`people(t)` gives boxes, or (box, face) pairs where face is who it shows, if anyone."""
        for i in range(round((end - start) * fps)):
            t = round(start + i / fps, 3)
            found = [p if isinstance(p[0], tuple) else (p, None) for p in people(t)]
            if self.faces is not None:
                self.faces.showing = [(box, who) for box, who in found if who is not None]
            picture = self.picture(t) if callable(self.picture) else self.picture
            update = self.room.observe(
                observation(t, [box for box, _ in found], objects), picture, skeleton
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
    assert all(v["room"]["occupancy"] == OCCUPIED for t, v in scene.views.items() if t >= 0.2)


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


def test_someone_appearing_beside_another_makes_them_uncertain():
    scene = Scene()
    scene.play(0, 10, lambda t: [sitting(100)] + ([sitting(180)] if t >= 5 else []))
    first, second = scene.segments(1)
    assert first.ended_by == "appeared_beside" and first.ended_at == 5000


def test_a_missed_detection_does_not_empty_the_room():
    scene = Scene()
    scene.play(0, 10, lambda t: [] if t in (3.0, 6.0, 6.1) else [sitting(100)])
    assert {v["room"]["occupancy"] for t, v in scene.views.items() if t > 0.1} == {OCCUPIED}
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
    scene.play(0, 1, lambda t: [standing(100)])
    assert scene.views[0.9]["tracks"][0]["pose"] == {"available": True}
    scene.play(1, 2, lambda t: [standing(100)], skeleton=True)
    points = scene.views[1.9]["tracks"][0]["pose"]["points"]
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
