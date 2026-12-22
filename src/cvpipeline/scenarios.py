"""Guided household recording protocol (20 scenarios) and dataset coverage analytics.

Targets build directly on the data collection gaps measured in PHASE_9A_1.md:
lying under blankets/on furniture, bending, hidden-leg sitting/standing, short slow walks,
low light, occlusions, two-person crossings, and empty-room false-positive scenes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from .annotations import GROUND_TRUTH_LABELS, POSTURE_EVAL_LABELS


@dataclass(frozen=True)
class RecordingScenario:
    id: str
    number: int
    title: str
    category: str
    instructions: str
    recommended_seconds: int
    camera_placement: str
    target_labels: tuple[str, ...]
    min_clips: int
    multi_person: bool
    priority: str  # "critical" | "high" | "standard"
    lighting_note: str


SCENARIOS: tuple[RecordingScenario, ...] = (
    RecordingScenario(
        id="standing_still",
        number=1,
        title="Standing still",
        category="Postures",
        instructions=(
            "Stand naturally facing the camera, then turn slightly sideways. "
            "Include a brief pause standing behind a counter or table if available."
        ),
        recommended_seconds=20,
        camera_placement="Fixed eye-level or chest-height camera showing full body head to feet.",
        target_labels=("standing", "person_present"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Record once in daylight and once under evening lamps.",
    ),
    RecordingScenario(
        id="sitting_chair",
        number=2,
        title="Sitting on a chair",
        category="Postures",
        instructions=(
            "Sit comfortably on a regular chair facing forward and at a 45-degree angle. "
            "Stay seated calmly with natural posture changes."
        ),
        recommended_seconds=20,
        camera_placement="Side or diagonal view showing hips, knees and feet where possible.",
        target_labels=("sitting", "person_present"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Normal indoor lighting.",
    ),
    RecordingScenario(
        id="sitting_sofa",
        number=3,
        title="Sitting on a sofa",
        category="Postures",
        instructions=(
            "Sit back naturally on the sofa, including leaning slightly forward "
            "or tucking one leg up. Keep shoulders and hips visible."
        ),
        recommended_seconds=25,
        camera_placement="Wide view showing the full sofa width so the detector sees the couch.",
        target_labels=("sitting", "person_present"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Normal indoor lighting.",
    ),
    RecordingScenario(
        id="sitting_dining_table",
        number=4,
        title="Sitting at a dining table",
        category="Hidden legs",
        instructions=(
            "Sit at a table where your lower legs are hidden from the camera. "
            "Lean slightly forward as if eating or working on a laptop."
        ),
        recommended_seconds=25,
        camera_placement="Normal room camera position where the tabletop hides the legs.",
        target_labels=("sitting", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="Important for hidden-leg sitting accuracy.",
    ),
    RecordingScenario(
        id="walking_normally",
        number=5,
        title="Walking normally",
        category="Movement",
        instructions=(
            "Walk naturally across the room, pause briefly, then walk back. "
            "Also walk toward and away from the camera."
        ),
        recommended_seconds=20,
        camera_placement="Wide angle capturing at least 2–3 metres of floor space.",
        target_labels=("walking", "person_present"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Normal indoor lighting.",
    ),
    RecordingScenario(
        id="walking_slowly",
        number=6,
        title="Walking slowly",
        category="Movement",
        instructions=(
            "Walk at a slow indoor pace (as if browsing or carrying a mug). "
            "Include walks toward, away from and across the camera."
        ),
        recommended_seconds=20,
        camera_placement="Same room position used for monitoring.",
        target_labels=("walking", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="Key failure case: slow walking confused with standing.",
    ),
    RecordingScenario(
        id="taking_one_two_steps",
        number=7,
        title="Taking one or two steps",
        category="Movement",
        instructions=(
            "Stand still for 3 seconds, take one or two short steps, stop for 3 seconds, "
            "and repeat in different directions."
        ),
        recommended_seconds=20,
        camera_placement="Fixed camera; do not move the camera during recording.",
        target_labels=("standing", "walking", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="Key failure case: short movements in small rooms.",
    ),
    RecordingScenario(
        id="lying_bed",
        number=8,
        title="Lying on a bed",
        category="Lying",
        instructions=(
            "Lie down on the bed without a blanket: a few seconds on your back, "
            "then on your side, then on your front."
        ),
        recommended_seconds=30,
        camera_placement="Elevated corner view showing the whole bed surface.",
        target_labels=("lying", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="Include daylight and dim bedroom lighting.",
    ),
    RecordingScenario(
        id="lying_sofa",
        number=9,
        title="Lying on a sofa",
        category="Lying",
        instructions=(
            "Stretch out lying down on the sofa on your back and side. "
            "Keep your head and legs inside the frame."
        ),
        recommended_seconds=25,
        camera_placement="Wide view showing the full sofa length.",
        target_labels=("lying", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="Normal living room lighting.",
    ),
    RecordingScenario(
        id="lying_under_blanket",
        number=10,
        title="Lying under a blanket",
        category="Lying",
        instructions=(
            "Lie on a bed or sofa first half-covered by a blanket (head and shoulders clear), "
            "then mostly covered up to the chin. Remain calm and still."
        ),
        recommended_seconds=30,
        camera_placement="Elevated or side corner showing head, shoulders and bed/sofa.",
        target_labels=("lying", "person_present"),
        min_clips=5,
        multi_person=False,
        priority="critical",
        lighting_note="Top accuracy gap from PHASE_9A_1.md.",
    ),
    RecordingScenario(
        id="bending_forward",
        number=11,
        title="Bending forward",
        category="Bending",
        instructions=(
            "Stand sideways to the camera, bend forward at the waist as if reaching into "
            "a low cupboard, hold for 2 seconds, then straighten up. Repeat 4–5 times."
        ),
        recommended_seconds=20,
        camera_placement="Side or 3/4 view showing torso, hips and knees clearly.",
        target_labels=("bending", "standing", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="No labelled bending exists in current datasets.",
    ),
    RecordingScenario(
        id="picking_up_object",
        number=12,
        title="Picking up an object",
        category="Bending",
        instructions=(
            "Place a light safe object on the floor. Walk to it, bend down, pick it up, "
            "stand back up, and put it back down. Repeat 3–4 times."
        ),
        recommended_seconds=20,
        camera_placement="Full-body view including the floor in front of the person.",
        target_labels=("bending", "standing", "walking", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="Good contrast against the floor helps pose landmarks.",
    ),
    RecordingScenario(
        id="sitting_to_standing",
        number=13,
        title="Sitting to standing",
        category="Transitions",
        instructions=(
            "Start seated calmly for 3 seconds, stand up naturally, stay standing 3 seconds. "
            "Repeat 3–4 times using a chair or sofa."
        ),
        recommended_seconds=25,
        camera_placement="Side or 3/4 view showing the seat and standing headroom.",
        target_labels=("sitting", "standing", "unknown"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Mark brief mid-motion transition spans as unknown if unclear.",
    ),
    RecordingScenario(
        id="standing_to_sitting",
        number=14,
        title="Standing to sitting",
        category="Transitions",
        instructions=(
            "Start standing calmly for 3 seconds, sit down onto a chair or sofa, "
            "stay seated 3 seconds. Repeat 3–4 times."
        ),
        recommended_seconds=25,
        camera_placement="Side or 3/4 view showing the seat and standing headroom.",
        target_labels=("standing", "sitting", "unknown"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Mark brief mid-motion transition spans as unknown if unclear.",
    ),
    RecordingScenario(
        id="walking_behind_furniture",
        number=15,
        title="Walking behind furniture",
        category="Occlusion",
        instructions=(
            "Walk behind a sofa, table or kitchen counter so your lower body is temporarily "
            "hidden, then emerge on the other side."
        ),
        recommended_seconds=20,
        camera_placement="Normal room view across furniture.",
        target_labels=("walking", "standing", "person_present"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Tests tracker continuity and hidden-leg posture handling.",
    ),
    RecordingScenario(
        id="entering_leaving_room",
        number=16,
        title="Entering and leaving a room",
        category="Tracking",
        instructions=(
            "Start with an empty room for 3 seconds. Enter through the doorway, pause briefly, "
            "then leave through the doorway and wait 3 seconds."
        ),
        recommended_seconds=20,
        camera_placement="Position where the doorway and central floor are both visible.",
        target_labels=("person_absent", "walking", "standing", "person_present"),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Measures arrival detection delay and exit handling.",
    ),
    RecordingScenario(
        id="two_people_crossing",
        number=17,
        title="Two people crossing",
        category="Multi-person",
        instructions=(
            "Two consenting participants walk across each other's paths from opposite sides, "
            "pause side by side, and separate again. Repeat twice."
        ),
        recommended_seconds=25,
        camera_placement="Wide view keeping both participants fully inside the frame.",
        target_labels=("walking", "standing", "person_present"),
        min_clips=3,
        multi_person=True,
        priority="high",
        lighting_note="Verify both participants have given explicit consent.",
    ),
    RecordingScenario(
        id="empty_rooms",
        number=18,
        title="Empty rooms",
        category="Negatives",
        instructions=(
            "Record the completely empty room with nobody inside. Leave chairs, cushions, "
            "lamps or curtains naturally in place. Optionally let a TV play quietly."
        ),
        recommended_seconds=30,
        camera_placement="Exact mounting angle used for monitoring.",
        target_labels=("person_absent",),
        min_clips=4,
        multi_person=False,
        priority="high",
        lighting_note="Measures false-positive presence rate.",
    ),
    RecordingScenario(
        id="clothes_hanging_doors",
        number=19,
        title="Clothes hanging on doors",
        category="Negatives",
        instructions=(
            "Record an empty room with coats, dressing gowns or clothes hanging on a door "
            "or over the back of a chair. Nobody should enter the frame."
        ),
        recommended_seconds=25,
        camera_placement="Frame the hanging clothes at typical household distance.",
        target_labels=("person_absent",),
        min_clips=3,
        multi_person=False,
        priority="high",
        lighting_note="Hard negative: checks stationary-person verification.",
    ),
    RecordingScenario(
        id="low_light_conditions",
        number=20,
        title="Low-light conditions",
        category="Lighting",
        instructions=(
            "Dim the room to realistic evening or night lamp light. Slowly walk in, sit down, "
            "stand up and lie down for a few seconds each."
        ),
        recommended_seconds=30,
        camera_placement="Normal monitoring camera position.",
        target_labels=("walking", "sitting", "standing", "lying", "person_present"),
        min_clips=4,
        multi_person=False,
        priority="critical",
        lighting_note="No bright backlight directly behind the person.",
    ),
)

SCENARIO_MAP: dict[str, RecordingScenario] = {s.id: s for s in SCENARIOS}


def list_scenarios() -> list[dict]:
    return [asdict(item) for item in SCENARIOS]


def compute_coverage(
    recordings: list[dict],
    annotations: list[dict],
    leakage: dict | None = None,
    min_participants_for_train: int = 2,
    min_participants_for_eval: int = 3,
    min_seconds_per_class: float = 30.0,
    split_unit: str = "participant",
) -> dict:
    """Compute dataset coverage, missing scenarios, class distribution and readiness.

    With `split_unit="session"` the final test is of the same people on another occasion, which
    two people are enough for (see dataset.SPLIT_UNITS).
    """
    participants = sorted(
        {
            p
            for rec in recordings
            for p in ([rec.get("participant_id")] + list(rec.get("participants") or []))
            if p
        }
    )
    rooms = sorted({rec["room_id"] for rec in recordings if rec.get("room_id")})
    cameras = sorted({rec["camera_position"] for rec in recordings if rec.get("camera_position")})
    lighting = Counter(rec.get("lighting") or "unknown" for rec in recordings)
    scenario_counts = Counter(rec.get("scenario") for rec in recordings if rec.get("scenario"))
    scenario_durations: dict[str, float] = {}
    for rec in recordings:
        sc = rec.get("scenario")
        if sc:
            scenario_durations[sc] = scenario_durations.get(sc, 0.0) + float(
                rec.get("duration_s") or 0.0
            )

    total_duration_s = round(sum(float(rec.get("duration_s") or 0.0) for rec in recordings), 1)

    class_seconds: dict[str, float] = {label: 0.0 for label in GROUND_TRUTH_LABELS}
    class_intervals: Counter[str] = Counter()
    labelled_by_rec: dict[str, float] = {}
    reviewed_intervals = 0
    for ann in annotations:
        if ann.get("provenance") not in ("human", "ai_corrected"):
            continue
        dur = max(0.0, float(ann.get("end_s", 0)) - float(ann.get("start_s", 0)))
        label = ann.get("label", "unknown")
        class_seconds[label] = class_seconds.get(label, 0.0) + dur
        class_intervals[label] += 1
        rec_id = ann.get("recording_id")
        if rec_id:
            labelled_by_rec[rec_id] = labelled_by_rec.get(rec_id, 0.0) + dur
        if ann.get("review_status") in ("reviewed", "approved"):
            reviewed_intervals += 1

    labelled_duration_s = round(sum(labelled_by_rec.values()), 1)

    missing_scenarios = []
    scenario_status = []
    for scenario in SCENARIOS:
        count = scenario_counts.get(scenario.id, 0)
        done = count >= scenario.min_clips
        if count == 0:
            missing_scenarios.append(scenario.id)
        scenario_status.append(
            {
                "id": scenario.id,
                "number": scenario.number,
                "title": scenario.title,
                "priority": scenario.priority,
                "category": scenario.category,
                "recorded_clips": count,
                "min_clips": scenario.min_clips,
                "duration_s": round(scenario_durations.get(scenario.id, 0.0), 1),
                "status": "complete" if done else ("partial" if count > 0 else "missing"),
            }
        )

    insufficient_classes = [
        {
            "label": label,
            "seconds": round(class_seconds.get(label, 0.0), 1),
            "target_seconds": min_seconds_per_class,
        }
        for label in POSTURE_EVAL_LABELS
        if class_seconds.get(label, 0.0) < min_seconds_per_class
    ]

    leakage_ok = True if leakage is None else bool(leakage.get("ok"))
    sealed = {rec["id"] for rec in recordings if rec.get("split") == "test_sealed"}
    sealed_labelled = {
        ann["label"]
        for ann in annotations
        if ann.get("recording_id") in sealed and ann.get("label") in POSTURE_EVAL_LABELS
    }
    core_classes_present = sum(
        1 for label in ("sitting", "standing", "lying") if class_seconds.get(label, 0.0) >= 10.0
    )

    training_blockers = []
    if len(participants) < min_participants_for_train:
        training_blockers.append(
            f"Record at least {min_participants_for_train} consenting participants "
            f"(currently {len(participants)})."
        )
    if core_classes_present < 2:
        training_blockers.append(
            "Label at least 10 s each of 2+ core postures (sitting, standing, lying)."
        )
    if not leakage_ok:
        training_blockers.append("Resolve dataset leakage or consent errors before training.")

    eval_blockers = []
    if split_unit == "participant" and len(participants) < min_participants_for_eval:
        eval_blockers.append(
            f"Need at least {min_participants_for_eval} participants for grouped train/val/"
            f"sealed-test evaluation (currently {len(participants)})."
        )
    if not sealed:
        eval_blockers.append(
            "No test recordings yet. Record some on another occasion with “Use for: Testing”."
        )
    elif len(sealed_labelled) < 2:
        eval_blockers.append("Label at least 2 postures in the test recordings.")
    if not leakage_ok:
        eval_blockers.append("Dataset leakage check did not pass.")

    return {
        "total_recordings": len(recordings),
        "participants": participants,
        "participant_count": len(participants),
        "rooms": rooms,
        "room_count": len(rooms),
        "camera_positions": cameras,
        "lighting_counts": dict(lighting),
        "total_duration_s": total_duration_s,
        "labelled_duration_s": labelled_duration_s,
        "labelled_ratio": (
            round(labelled_duration_s / total_duration_s, 3) if total_duration_s > 0 else 0.0
        ),
        "total_ground_truth_intervals": sum(class_intervals.values()),
        "reviewed_intervals": reviewed_intervals,
        "class_distribution": [
            {
                "label": label,
                "seconds": round(class_seconds.get(label, 0.0), 1),
                "intervals": int(class_intervals.get(label, 0)),
                "sufficient": class_seconds.get(label, 0.0) >= min_seconds_per_class,
            }
            for label in GROUND_TRUTH_LABELS
        ],
        "scenarios": scenario_status,
        "missing_scenarios": missing_scenarios,
        "insufficient_classes": insufficient_classes,
        "tested_classes": sorted(sealed_labelled),
        "training_ready": len(training_blockers) == 0,
        "training_blockers": training_blockers,
        "evaluation_ready": len(eval_blockers) == 0,
        "evaluation_blockers": eval_blockers,
    }
