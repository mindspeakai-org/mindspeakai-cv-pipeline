"""A long session keeps only what it needs: nothing grows with the number of frames.

A controlled simulation, like test_room: people come in, sit, stand and leave over and over,
beside a coat that is detected now and then. The 30-minute run on real frames is
backend/scripts/monitor_soak.py (PHASE_9A.md).
"""

import tracemalloc

from test_room import PICTURE, Poses, observation, sitting, standing

from cvpipeline.room import Room

FPS = 10
CYCLE = 60  # seconds: someone walks in, sits, stands up and walks out, then nobody for a while


def people(t: float) -> tuple[list, list]:
    """Reported and weak boxes at `t`: one visitor a minute, two at a time half the time."""
    phase = t % CYCLE
    found = []
    if phase < 4:
        found.append(standing(40 + 60 * phase))
    elif phase < 30:
        found.append(sitting(300))
    elif phase < 34:
        found.append(standing(300 + 60 * (phase - 30)))
    if (t // CYCLE) % 2 and 10 <= phase < 40:
        found.append(standing(60 + 2 * (phase - 10)))  # someone else, pacing slowly
    coat = standing(560)
    # scored above the threshold for a moment every 17 seconds, weakly the rest of the time
    reported, weak = (found + [coat], []) if t % 17 < 0.3 else (found, [coat])
    return reported, weak


def sizes(room: Room) -> dict:
    return {
        "people": len(room.people),
        "held": len(room._held),
        "held_segments": len(room._held_segments),
        "tracks": len(room._tracker.tracks),
        "recently_left": len(room._recently_left),
        "saved": len(room._saved),
        "readings": max((len(p.readings) for p in room.people.values()), default=0),
        "votes": max((len(p.votes) for p in room.people.values()), default=0),
    }


def test_a_long_session_keeps_bounded_state_and_memory():
    room = Room("long", Poses())
    tracemalloc.start()
    largest: dict[str, int] = {}
    memory = {}
    frames = 10 * 60 * FPS
    for i in range(frames):
        t = i / FPS
        reported, weak = people(t)
        update = room.observe(observation(t, reported, (), weak), PICTURE)
        assert update.view["room"]["followed"] <= 2  # the coat is never counted
        for name, size in sizes(room).items():
            largest[name] = max(largest.get(name, 0), size)
        if i in (3 * 60 * FPS, frames - 1):
            memory[i] = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    room.close()
    # Everyone and everything ended is let go; recent readings cover two seconds
    assert largest["people"] <= 4 and largest["tracks"] <= 6
    assert largest["held"] <= 2 and largest["held_segments"] <= 4
    assert largest["recently_left"] <= 4
    assert largest["saved"] <= largest["people"] + 1  # open intervals only
    assert largest["readings"] <= 2 * FPS + 2
    assert largest["votes"] == 0
    # From minute 3 to minute 10, memory in use grows by less than 1 MB
    assert memory[frames - 1] - memory[3 * 60 * FPS] < 1_000_000, memory
