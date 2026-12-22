"""Human-in-the-loop annotation schema, interval operations and evaluation CSV export.

Ground-truth labels are kept strictly separate from AI suggestions: an AI prediction never
becomes ground truth unless a human explicitly saves or corrects it, which records provenance
(`ai_corrected` or `human`), review status and annotation version.
"""

from __future__ import annotations

import csv
import io
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

GROUND_TRUTH_LABELS = (
    "standing",
    "sitting",
    "walking",
    "lying",
    "bending",
    "unknown",
    "person_present",
    "person_absent",
)
POSTURE_EVAL_LABELS = ("standing", "sitting", "walking", "lying", "bending")
OCCLUSION_STATES = ("none", "partial", "heavy")
VISIBILITY_STATES = ("full", "upper_only", "lower_only", "poor", "hidden")
PROVENANCE_TYPES = ("human", "ai_corrected")
SUGGESTION_PROVENANCE = "ai_suggested"
REVIEW_STATUSES = ("draft", "reviewed", "approved")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class AnnotationInterval:
    id: str
    recording_id: str
    start_s: float
    end_s: float
    label: str
    track_id: int | None = None
    participant_id: str = ""
    bbox: list[float] | None = None  # normalised [x1, y1, x2, y2] in [0, 1]
    occlusion: str = "none"
    visibility: str = "full"
    uncertain: bool = False
    missed_person: bool = False
    notes: str = ""
    provenance: str = "human"
    review_status: str = "draft"
    annotation_version: int = 1
    updated_at: str = field(default_factory=_now)

    def validate(self) -> None:
        if self.end_s <= self.start_s:
            raise ValueError("Annotation end time must be after start time")
        if self.start_s < 0:
            raise ValueError("Annotation start time cannot be negative")
        if self.label not in GROUND_TRUTH_LABELS:
            raise ValueError(
                f"Unknown label '{self.label}'. Choose from: {', '.join(GROUND_TRUTH_LABELS)}"
            )
        if self.occlusion not in OCCLUSION_STATES:
            raise ValueError(f"Unknown occlusion state '{self.occlusion}'")
        if self.visibility not in VISIBILITY_STATES:
            raise ValueError(f"Unknown visibility state '{self.visibility}'")
        if self.provenance not in PROVENANCE_TYPES:
            raise ValueError(
                "Ground-truth provenance must be 'human' or 'ai_corrected', "
                f"never '{self.provenance}'"
            )
        if self.review_status not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status '{self.review_status}'")
        if self.bbox is not None:
            if len(self.bbox) != 4:
                raise ValueError("Bounding box must have 4 values: [x1, y1, x2, y2]")
            x1, y1, x2, y2 = (float(v) for v in self.bbox)
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError("Bounding box coordinates must be normalised within [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


def split_interval(
    interval: AnnotationInterval, split_at_s: float, new_version: int | None = None
) -> tuple[AnnotationInterval, AnnotationInterval]:
    """Split an annotation interval into two contiguous intervals at `split_at_s`."""
    if not (interval.start_s < split_at_s < interval.end_s):
        raise ValueError("Split time must be strictly inside the interval")
    version = new_version if new_version is not None else interval.annotation_version + 1
    stamp = _now()
    left = AnnotationInterval(
        id=uuid.uuid4().hex[:16],
        recording_id=interval.recording_id,
        start_s=round(interval.start_s, 3),
        end_s=round(split_at_s, 3),
        label=interval.label,
        track_id=interval.track_id,
        participant_id=interval.participant_id,
        bbox=list(interval.bbox) if interval.bbox else None,
        occlusion=interval.occlusion,
        visibility=interval.visibility,
        uncertain=interval.uncertain,
        missed_person=interval.missed_person,
        notes=interval.notes,
        provenance=interval.provenance,
        review_status=interval.review_status,
        annotation_version=version,
        updated_at=stamp,
    )
    right = AnnotationInterval(
        id=uuid.uuid4().hex[:16],
        recording_id=interval.recording_id,
        start_s=round(split_at_s, 3),
        end_s=round(interval.end_s, 3),
        label=interval.label,
        track_id=interval.track_id,
        participant_id=interval.participant_id,
        bbox=list(interval.bbox) if interval.bbox else None,
        occlusion=interval.occlusion,
        visibility=interval.visibility,
        uncertain=interval.uncertain,
        missed_person=interval.missed_person,
        notes=interval.notes,
        provenance=interval.provenance,
        review_status=interval.review_status,
        annotation_version=version,
        updated_at=stamp,
    )
    left.validate()
    right.validate()
    return left, right


def merge_intervals(
    first: AnnotationInterval,
    second: AnnotationInterval,
    max_gap_s: float = 0.5,
    new_version: int | None = None,
) -> AnnotationInterval:
    """Merge two nearby or overlapping intervals sharing the same label and track/participant."""
    a, b = sorted((first, second), key=lambda item: (item.start_s, item.end_s))
    if a.recording_id != b.recording_id:
        raise ValueError("Cannot merge intervals from different recordings")
    if a.label != b.label:
        raise ValueError("Cannot merge intervals with different labels")
    if a.participant_id != b.participant_id:
        raise ValueError("Cannot merge intervals for different participants")
    if b.start_s - a.end_s > max_gap_s:
        raise ValueError(f"Intervals are too far apart to merge (gap > {max_gap_s:.1f}s)")
    version = (
        new_version
        if new_version is not None
        else max(a.annotation_version, b.annotation_version) + 1
    )
    notes = "; ".join(n for n in (a.notes.strip(), b.notes.strip()) if n)
    provenance = "ai_corrected" if "ai_corrected" in (a.provenance, b.provenance) else "human"
    merged = AnnotationInterval(
        id=uuid.uuid4().hex[:16],
        recording_id=a.recording_id,
        start_s=round(a.start_s, 3),
        end_s=round(max(a.end_s, b.end_s), 3),
        label=a.label,
        track_id=a.track_id if a.track_id == b.track_id else None,
        participant_id=a.participant_id,
        bbox=list(a.bbox) if a.bbox else (list(b.bbox) if b.bbox else None),
        occlusion=a.occlusion if a.occlusion == b.occlusion else "partial",
        visibility=a.visibility if a.visibility == b.visibility else "poor",
        uncertain=a.uncertain or b.uncertain,
        missed_person=a.missed_person or b.missed_person,
        notes=notes,
        provenance=provenance,
        review_status="draft",
        annotation_version=version,
        updated_at=_now(),
    )
    merged.validate()
    return merged


def promote_suggestion(
    suggestion: dict,
    recording_id: str,
    label_override: str | None = None,
    participant_id: str = "",
    review_status: str = "reviewed",
    annotation_version: int = 1,
) -> AnnotationInterval:
    """Explicitly turn an AI suggestion into a human-reviewed ground-truth annotation."""
    raw_bbox = suggestion.get("bbox")
    clean_bbox = None
    if isinstance(raw_bbox, list | tuple) and len(raw_bbox) == 4:
        bx1, by1, bx2, by2 = (max(0.0, min(1.0, float(v))) for v in raw_bbox)
        if bx1 < bx2 and by1 < by2:
            clean_bbox = [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)]
    interval = AnnotationInterval(
        id=uuid.uuid4().hex[:16],
        recording_id=recording_id,
        start_s=round(float(suggestion["start_s"]), 3),
        end_s=round(float(suggestion["end_s"]), 3),
        label=label_override or suggestion["label"],
        track_id=suggestion.get("track_id"),
        participant_id=participant_id,
        bbox=clean_bbox,
        occlusion="none",
        visibility="full",
        uncertain=False,
        missed_person=False,
        notes=f"Confirmed from AI suggestion ({suggestion.get('confidence', 'n/a')})",
        provenance="ai_corrected",
        review_status=review_status,
        annotation_version=annotation_version,
        updated_at=_now(),
    )
    interval.validate()
    return interval


def export_labels_csv(recordings: list[dict], annotations: list[dict]) -> str:
    """Render `video,start,end,posture,person,room` CSV compatible with `human.py --split own`.

    Only non-uncertain ground-truth intervals with posture evaluation labels (standing, sitting,
    walking, lying, bending) are exported. AI suggestions are never included.
    """
    rec_map = {rec["id"]: rec for rec in recordings}
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["video", "start", "end", "posture", "person", "room"])
    rows = sorted(
        annotations,
        key=lambda item: (item["recording_id"], float(item["start_s"]), float(item["end_s"])),
    )
    for item in rows:
        if item.get("provenance") not in PROVENANCE_TYPES:
            continue
        if item.get("uncertain"):
            continue
        if item.get("label") not in POSTURE_EVAL_LABELS:
            continue
        rec = rec_map.get(item["recording_id"])
        if rec is None:
            continue
        person = item.get("participant_id") or rec.get("participant_id") or "unknown"
        room = rec.get("room_id") or "unknown"
        video = rec.get("relative_path") or rec.get("filename") or item["recording_id"]
        writer.writerow(
            [
                video,
                f"{float(item['start_s']):.3f}",
                f"{float(item['end_s']):.3f}",
                item["label"],
                person,
                room,
            ]
        )
    return output.getvalue()
