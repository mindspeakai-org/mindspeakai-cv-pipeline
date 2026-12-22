"""Versioned household dataset manifest, integrity checks, splitting, export/import and deletion.

All footage remains local. Manifests track recording metadata, participant/room/session IDs,
consent, annotation version, dataset split and SHA-256 checksums so splits stay reproducible
and free of leakage across participants, rooms, sessions and duplicate files.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

MANIFEST_SCHEMA_VERSION = 1
SPLITS = ("unassigned", "train", "dev", "val", "test_sealed")
LIGHTING_CONDITIONS = ("daylight", "indoor_bright", "indoor_dim", "evening_lamp", "night_low_light")
OCCLUSION_LEVELS = ("none", "partial", "heavy")
SOURCES = ("webcam", "phone", "upload")
REVIEW_STATUSES = ("unreviewed", "in_progress", "reviewed", "approved")
DEFAULT_RATIOS = {"train": 0.60, "dev": 0.10, "val": 0.15, "test_sealed": 0.15}
# What must never be on both sides of the final test. "participant": people, the strict test, of
# how it does on people it has never seen. "session": sittings, so a household of two can test on
# another day's footage of the same people, which says nothing about anyone else.
SPLIT_UNITS = ("participant", "session")
RECORDING_ID = re.compile(r"[0-9a-f]{16}")
VIDEO_NAME = re.compile(r"video\.(mp4|webm|mov|mkv|avi|mpg)")
MAX_BUNDLE_BYTES = 50 * 1024**3  # unpacked


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class RecordingEntry:
    id: str
    filename: str
    sha256: str
    duration_s: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    participant_id: str = ""
    participants: list[str] = field(default_factory=list)
    room_id: str = ""
    session_id: str = ""
    camera_position: str = "default"
    scenario: str = ""
    lighting: str = "daylight"
    occlusion: str = "none"
    annotation_version: int = 0
    review_status: str = "unreviewed"
    consent: bool = False
    consent_at: str | None = None
    source: str = "upload"
    split: str = "unassigned"
    sealed_at: str | None = None
    notes: str = ""
    created_at: str = field(default_factory=now_iso)

    def all_participants(self) -> list[str]:
        found = [p for p in self.participants if p]
        if self.participant_id and self.participant_id not in found:
            found.insert(0, self.participant_id)
        return sorted(set(found))


@dataclass
class DatasetManifest:
    dataset_id: str = "household-main"
    schema_version: int = MANIFEST_SCHEMA_VERSION
    version: int = 1
    split_seed: int | None = None
    split_ratios: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_RATIOS))
    split_unit: str = "participant"  # one of SPLIT_UNITS
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    recordings: list[RecordingEntry] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "schema_version": self.schema_version,
            "version": self.version,
            "split_seed": self.split_seed,
            "split_ratios": self.split_ratios,
            "split_unit": self.split_unit,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "recordings": [asdict(entry) for entry in self.recordings],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> DatasetManifest:
        entries = [RecordingEntry(**item) for item in raw.get("recordings", [])]
        return cls(
            dataset_id=raw.get("dataset_id", "household-main"),
            schema_version=int(raw.get("schema_version", MANIFEST_SCHEMA_VERSION)),
            version=int(raw.get("version", 1)),
            split_seed=raw.get("split_seed"),
            split_ratios=dict(raw.get("split_ratios", DEFAULT_RATIOS)),
            split_unit=raw.get("split_unit", "participant"),
            created_at=raw.get("created_at", now_iso()),
            updated_at=raw.get("updated_at", now_iso()),
            recordings=entries,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        temp.replace(path)

    @classmethod
    def load(cls, path: Path) -> DatasetManifest:
        return cls.from_dict(json.loads(path.read_text()))


def find_duplicates(manifest: DatasetManifest) -> dict:
    """Detect exact SHA-256 duplicates and likely near-duplicates."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    by_sig: dict[tuple, list[str]] = defaultdict(list)
    for rec in manifest.recordings:
        if rec.sha256:
            by_hash[rec.sha256].append(rec.id)
        if rec.duration_s > 0 and rec.participant_id and rec.scenario:
            sig = (
                rec.participant_id,
                rec.room_id,
                rec.scenario,
                round(rec.duration_s, 1),
                rec.width,
                rec.height,
            )
            by_sig[sig].append(rec.id)
    exact = [{"sha256": sha, "recording_ids": ids} for sha, ids in by_hash.items() if len(ids) > 1]
    near = [
        {"signature": list(sig), "recording_ids": ids}
        for sig, ids in by_sig.items()
        if len(ids) > 1 and len({r.sha256 for r in manifest.recordings if r.id in ids}) > 1
    ]
    return {"exact": exact, "near": near}


def check_leakage(manifest: DatasetManifest) -> dict:
    """Verify no participant, session, or duplicate recording leaks across splits.

    Recordings not yet assigned to a split are trained on, so they count against the sealed test.
    Where the manifest keeps sessions apart (SPLIT_UNITS), the same person on both sides is a
    warning: the test is then of those people only.

    Reports room overlap as a warning (rooms may legitimately be shared when a household has
    fewer rooms than splits, unless room_disjoint evaluation is required) and flags any
    missing consent or unsealed/contaminated test_sealed membership as errors.
    """
    errors: list[dict] = []
    warnings: list[dict] = []

    def crosses(splits: set[str]) -> bool:
        """In more than one split, where being unassigned only matters beside the sealed test."""
        return len(splits - {"unassigned"}) > 1 or {"unassigned", "test_sealed"} <= splits

    # 1. Exact duplicate recordings across different splits
    by_hash: dict[str, list[RecordingEntry]] = defaultdict(list)
    for rec in manifest.recordings:
        if rec.sha256:
            by_hash[rec.sha256].append(rec)
    for sha, recs in by_hash.items():
        if len(recs) > 1:
            splits = sorted({r.split for r in recs})
            if len(splits) > 1:
                errors.append(
                    {
                        "kind": "duplicate_across_splits",
                        "sha256": sha,
                        "recording_ids": [r.id for r in recs],
                        "splits": splits,
                        "message": (
                            "Identical file appears in multiple splits: " + ", ".join(splits)
                        ),
                    }
                )
            else:
                warnings.append(
                    {
                        "kind": "duplicate_in_split",
                        "sha256": sha,
                        "recording_ids": [r.id for r in recs],
                        "splits": splits,
                        "message": "Duplicate recording detected in the same split.",
                    }
                )

    # 2. Participant overlap across splits
    participant_splits: dict[str, set[str]] = defaultdict(set)
    participant_recs: dict[str, list[str]] = defaultdict(list)
    for rec in manifest.recordings:
        for person in rec.all_participants():
            participant_splits[person].add(rec.split)
            participant_recs[person].append(rec.id)
    for person, splits in sorted(participant_splits.items()):
        if crosses(splits):
            strict = manifest.split_unit == "participant"
            (errors if strict else warnings).append(
                {
                    "kind": "participant_leakage" if strict else "same_people_tested",
                    "participant_id": person,
                    "splits": sorted(splits),
                    "recording_ids": participant_recs[person],
                    "message": (
                        f"Participant '{person}' appears in multiple splits: "
                        f"{', '.join(sorted(splits))}"
                        + ("" if strict else ". The test says nothing about new people.")
                    ),
                }
            )

    # 3. Session overlap across splits (prevents adjacent-frame leakage)
    session_splits: dict[str, set[str]] = defaultdict(set)
    session_recs: dict[str, list[str]] = defaultdict(list)
    for rec in manifest.recordings:
        if rec.session_id:
            session_splits[rec.session_id].add(rec.split)
            session_recs[rec.session_id].append(rec.id)
    for sess, splits in sorted(session_splits.items()):
        if crosses(splits):
            errors.append(
                {
                    "kind": "session_leakage",
                    "session_id": sess,
                    "splits": sorted(splits),
                    "recording_ids": session_recs[sess],
                    "message": (
                        f"Session '{sess}' is split across multiple sets: "
                        f"{', '.join(sorted(splits))}"
                    ),
                }
            )

    # 4. Room overlap across splits (reported explicitly as warning)
    room_splits: dict[str, set[str]] = defaultdict(set)
    for rec in manifest.recordings:
        if rec.room_id and rec.split != "unassigned":
            room_splits[rec.room_id].add(rec.split)
    shared_rooms = {
        room: sorted(splits) for room, splits in sorted(room_splits.items()) if len(splits) > 1
    }
    if shared_rooms:
        warnings.append(
            {
                "kind": "room_overlap",
                "rooms": shared_rooms,
                "message": (
                    f"{len(shared_rooms)} room(s) appear in more than one split. "
                    "Record in separate rooms for strict room-independent evaluation."
                ),
            }
        )

    # 5. Consent verification
    no_consent = [r.id for r in manifest.recordings if not r.consent]
    if no_consent:
        errors.append(
            {
                "kind": "missing_consent",
                "recording_ids": no_consent,
                "message": f"{len(no_consent)} recording(s) are missing recorded consent.",
            }
        )

    # 6. Sealed test set integrity
    sealed_recs = [r for r in manifest.recordings if r.split == "test_sealed"]
    unmarked = [r.id for r in sealed_recs if not r.sealed_at]
    if unmarked:
        warnings.append(
            {
                "kind": "sealed_missing_timestamp",
                "recording_ids": unmarked,
                "message": "Sealed test recording(s) lack a seal timestamp.",
            }
        )

    split_counts = Counter(r.split for r in manifest.recordings)
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "split_counts": {split: split_counts.get(split, 0) for split in SPLITS},
        "participants_by_split": {
            split: sorted(
                {
                    person
                    for r in manifest.recordings
                    if r.split == split
                    for person in r.all_participants()
                }
            )
            for split in SPLITS
        },
        "rooms_by_split": {
            split: sorted(
                {r.room_id for r in manifest.recordings if r.split == split and r.room_id}
            )
            for split in SPLITS
        },
    }


def _components(recordings: list[RecordingEntry], unit: str) -> list[list[RecordingEntry]]:
    """Group recordings that share a session or a checksum, or (unless sessions are the unit) a
    participant, directly or through others."""
    parent: dict[str, str] = {r.id: r.id for r in recordings}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_key: dict[tuple[str, str], str] = {}
    for rec in recordings:
        keys: list[tuple[str, str]] = []
        if unit == "participant":
            keys += [("p", person) for person in rec.all_participants()]
        if rec.session_id:
            keys.append(("s", rec.session_id))
        if rec.sha256:
            keys.append(("h", rec.sha256))
        for key in keys:
            if key in by_key:
                union(rec.id, by_key[key])
            else:
                by_key[key] = rec.id

    groups: dict[str, list[RecordingEntry]] = defaultdict(list)
    for rec in recordings:
        groups[find(rec.id)].append(rec)
    return list(groups.values())


def split_dataset(
    manifest: DatasetManifest,
    seed: int = 42,
    ratios: dict[str, float] | None = None,
    keep_sealed: bool = True,
    group_by_room: bool = False,
    unit: str | None = None,
) -> dict:
    """Reproducibly assign recordings into train, dev, val and test_sealed.

    Connected components sharing a participant, session or checksum always stay together so no
    leakage occurs. Previously sealed `test_sealed` recordings remain locked when
    `keep_sealed=True`. `unit` (one of SPLIT_UNITS) is kept in the manifest for later checks.
    """
    unit = unit or manifest.split_unit
    if unit not in SPLIT_UNITS:
        raise ValueError(f"Unknown split unit '{unit}'")
    manifest.split_unit = unit
    target_ratios = dict(ratios or manifest.split_ratios or DEFAULT_RATIOS)
    for key in ("train", "dev", "val", "test_sealed"):
        if target_ratios.get(key, 0.0) < 0:
            raise ValueError(f"Split ratio for '{key}' cannot be negative")
    total_ratio = sum(target_ratios.get(k, 0.0) for k in ("train", "dev", "val", "test_sealed"))
    if total_ratio <= 0:
        raise ValueError("Split ratios must sum to a positive number")
    norm = {
        k: target_ratios.get(k, 0.0) / total_ratio for k in ("train", "dev", "val", "test_sealed")
    }

    sealed_locked = [
        r for r in manifest.recordings if keep_sealed and r.split == "test_sealed" and r.sealed_at
    ]
    sealed_ids = {r.id for r in sealed_locked}
    pool = [r for r in manifest.recordings if r.id not in sealed_ids]

    # When sealed recordings already exist, exclude any recordings sharing their participants,
    # sessions or hashes from train/dev/val — lock them with test_sealed to avoid leakage.
    sealed_people = (
        {p for r in sealed_locked for p in r.all_participants()} if unit == "participant" else set()
    )
    sealed_sessions = {r.session_id for r in sealed_locked if r.session_id}
    sealed_hashes = {r.sha256 for r in sealed_locked if r.sha256}
    assignable: list[RecordingEntry] = []
    for rec in pool:
        touches_sealed = (
            bool(set(rec.all_participants()) & sealed_people)
            or (rec.session_id in sealed_sessions if rec.session_id else False)
            or (rec.sha256 in sealed_hashes if rec.sha256 else False)
        )
        if touches_sealed and keep_sealed:
            rec.split = "test_sealed"
            rec.sealed_at = rec.sealed_at or now_iso()
        else:
            assignable.append(rec)

    components = _components(assignable, unit)
    if group_by_room:
        # Merge components that share a room as well when strict room-disjoint splits are requested.
        room_to_idx: dict[str, int] = {}
        merged: list[list[RecordingEntry]] = []
        comp_target = list(range(len(components)))

        def find_c(i: int) -> int:
            while comp_target[i] != i:
                comp_target[i] = comp_target[comp_target[i]]
                i = comp_target[i]
            return i

        for idx, comp in enumerate(components):
            for rec in comp:
                if rec.room_id:
                    if rec.room_id in room_to_idx:
                        ra, rb = find_c(idx), find_c(room_to_idx[rec.room_id])
                        if ra != rb:
                            comp_target[rb] = ra
                    else:
                        room_to_idx[rec.room_id] = idx
        buckets: dict[int, list[RecordingEntry]] = defaultdict(list)
        for idx, comp in enumerate(components):
            buckets[find_c(idx)].extend(comp)
        merged = list(buckets.values())
        components = merged

    rng = random.Random(seed)
    # Deterministic tie-breaking by sorted recording ids before shuffling.
    components.sort(key=lambda grp: sorted(r.id for r in grp))
    rng.shuffle(components)

    # Track current duration/count assigned to each split.
    split_order = ("train", "dev", "val", "test_sealed")
    assigned_weight: dict[str, float] = {k: 0.0 for k in split_order}
    for rec in manifest.recordings:
        if rec.split == "test_sealed" and keep_sealed and rec.id in sealed_ids:
            assigned_weight["test_sealed"] += max(rec.duration_s, 1.0)

    # Assign remaining groups strictly across train/dev/val when test_sealed is already locked,
    # so the sealed evaluation set never mutates or grows during re-splits.
    eligible_splits = ("train", "dev", "val") if (keep_sealed and sealed_locked) else split_order
    elig_total = sum(norm[k] for k in eligible_splits)
    if elig_total <= 0:
        eligible_splits = split_order
        elig_total = 1.0
    pool_weight = sum(max(r.duration_s, 1.0) for r in assignable) or 1.0
    assigned_pool: dict[str, float] = {k: 0.0 for k in eligible_splits}
    stamp = now_iso()
    for comp in components:
        weight = sum(max(r.duration_s, 1.0) for r in comp)

        def deficit(name: str) -> float:
            share = norm[name] / elig_total
            if share <= 0:
                return -1e9
            target = share * pool_weight
            return (target - assigned_pool[name]) / max(target, 1.0)

        chosen = max(eligible_splits, key=deficit)
        for rec in comp:
            rec.split = chosen
            if chosen == "test_sealed":
                rec.sealed_at = rec.sealed_at or stamp
            else:
                rec.sealed_at = None
        assigned_pool[chosen] += weight

    manifest.split_seed = seed
    manifest.split_ratios = norm
    manifest.version += 1
    manifest.updated_at = stamp
    report = check_leakage(manifest)
    return {
        "seed": seed,
        "ratios": norm,
        "unit": unit,
        "version": manifest.version,
        "leakage": report,
    }


def export_dataset_bundle(
    manifest: DatasetManifest,
    annotations_by_recording: dict[str, list[dict]],
    output_zip: Path,
    video_paths: dict[str, Path] | None = None,
    include_videos: bool = False,
) -> dict:
    """Export manifest, annotations and optionally local video files into a zip bundle."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    files_written = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest.to_dict(), indent=2) + "\n")
        files_written += 1
        archive.writestr(
            "annotations.json",
            json.dumps(annotations_by_recording, indent=2) + "\n",
        )
        files_written += 1
        if include_videos and video_paths:
            for rec in manifest.recordings:
                src = video_paths.get(rec.id)
                if src is not None and src.exists():
                    archive.write(src, arcname=f"videos/{rec.id}/{rec.filename}")
                    files_written += 1
    return {
        "path": str(output_zip),
        "files": files_written,
        "recordings": len(manifest.recordings),
        "include_videos": include_videos,
        "sha256": file_sha256(output_zip),
    }


def _check_entry(entry: RecordingEntry) -> None:
    """A bundle comes from outside: its ids and names become folders and files here."""
    if not RECORDING_ID.fullmatch(str(entry.id)) or not VIDEO_NAME.fullmatch(str(entry.filename)):
        raise ValueError("The bundle has a recording with an unsafe id or file name")
    if entry.consent is not True:
        raise ValueError(f"Recording {entry.id} has no recorded consent, so it can't be imported")
    known = (
        (entry.lighting, LIGHTING_CONDITIONS),
        (entry.occlusion, OCCLUSION_LEVELS),
        (entry.source, SOURCES),
        (entry.split, SPLITS),
        (entry.review_status, REVIEW_STATUSES),
    )
    numbers = (entry.duration_s, entry.fps, entry.width, entry.height, entry.annotation_version)
    texts = (entry.participant_id, *entry.participants, entry.room_id, entry.session_id,
             entry.camera_position, entry.scenario, entry.notes, entry.sha256)  # fmt: skip
    fits = (
        all(value in allowed for value, allowed in known)
        and all(type(n) in (int, float) and 0 <= n < math.inf for n in numbers)
        and all(isinstance(text, str) for text in texts)
        and all(_is_time(t) for t in (entry.created_at, entry.consent_at, entry.sealed_at) if t)
        and entry.created_at
    )
    if not fits:
        raise ValueError(f"Recording {entry.id} has details this version doesn't know")


def _is_time(text: str) -> bool:
    try:
        return datetime.fromisoformat(text).tzinfo is not None
    except (TypeError, ValueError):
        return False


def import_dataset_bundle(
    bundle_zip: Path,
    target_videos_dir: Path,
    known_ids: frozenset[str] = frozenset(),
) -> tuple[DatasetManifest, dict[str, list[dict]], list[str]]:
    """Import a dataset bundle made by export_dataset_bundle, checking everything in it.

    Recordings in `known_ids` are already here and are never overwritten. Nothing is put in
    `target_videos_dir` unless the whole bundle is sound; raises ValueError where it isn't.
    """
    if not bundle_zip.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle_zip}")
    target_videos_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    try:
        with (
            zipfile.ZipFile(bundle_zip) as archive,
            tempfile.TemporaryDirectory(dir=target_videos_dir, prefix=".import-") as staging,
        ):
            names = set(archive.namelist())
            if "manifest.json" not in names:
                raise ValueError("Bundle is missing manifest.json")
            if sum(item.file_size for item in archive.infolist()) > MAX_BUNDLE_BYTES:
                raise ValueError("The bundle is too large")
            manifest = DatasetManifest.from_dict(json.loads(archive.read("manifest.json")))
            annotations: dict[str, list[dict]] = {}
            if "annotations.json" in names:
                annotations = json.loads(archive.read("annotations.json"))
            for entry in manifest.recordings:
                _check_entry(entry)
            wanted = {f"videos/{r.id}/{r.filename}": r for r in manifest.recordings}
            for name in sorted(names - {"manifest.json", "annotations.json"} - set(wanted)):
                warnings.append(f"Skipped unknown or unsafe archive entry: {name}")
            ready = []
            for name, rec in wanted.items():
                if name not in names or rec.id in known_ids:
                    continue
                folder = Path(staging) / rec.id
                folder.mkdir()
                with archive.open(name) as src, (folder / rec.filename).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if file_sha256(folder / rec.filename) != rec.sha256:
                    raise ValueError(f"Checksum mismatch for imported recording {rec.id}")
                ready.append(folder)
            for folder in ready:
                shutil.rmtree(target_videos_dir / folder.name, ignore_errors=True)
                folder.replace(target_videos_dir / folder.name)
    except (zipfile.BadZipFile, KeyError, TypeError, AttributeError, UnicodeDecodeError) as error:
        raise ValueError("This isn't a dataset bundle exported from here") from error
    return manifest, annotations, warnings


def affected_models_for_deletion(
    models_meta: list[dict],
    recording_id: str | None = None,
    participant_id: str | None = None,
) -> list[dict]:
    """Identify trained model versions that used a recording or participant being deleted."""
    affected = []
    for meta in models_meta:
        used_recs = set(meta.get("training_recording_ids") or [])
        used_people = set(meta.get("participant_ids") or [])
        reasons = []
        if recording_id and recording_id in used_recs:
            reasons.append(f"recording {recording_id}")
        if participant_id and participant_id in used_people:
            reasons.append(f"participant {participant_id}")
        if reasons:
            affected.append(
                {
                    "version_id": meta.get("version_id"),
                    "active": bool(meta.get("active")),
                    "reasons": reasons,
                    "retrain_required": True,
                    "note": (
                        "This model learned from the deleted data. "
                        "Weights cannot selectively unlearn a single sample; "
                        "delete/deactivate it or retrain from the remaining dataset."
                    ),
                }
            )
    return affected
