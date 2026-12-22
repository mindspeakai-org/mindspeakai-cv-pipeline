"""Phase 9A.2 performance & accuracy benchmark comparing detector/pose scheduling and runtimes.

Uses ONLY development footage (never Phase 9A held-out `test` or CAUCAFall `fresh`).
Measures genuine processed FPS, detector inference frequency, fresh pose frequency, median/P95
latency, CPU cores busy, RSS memory, presence P/R, posture F1, lying F1, tracking continuity,
identity switches and arrival detection delay.

Example:
  uv run --project ../backend python evaluation/benchmark_9a2.py /home/masa84/t1 \
      --out evaluation/results/phase9a2/bench-speed.json
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from human import (
    CAVIAR,
    caviar_truth,
    durations,
    posture_clips,
)
from human_speed import _load, _rss_mb, _spread, footage

import cvpipeline.room as room_mod
from cvpipeline.device import video_images
from cvpipeline.faces import FaceReader
from cvpipeline.pose import PoseEstimator
from cvpipeline.room import Room
from cvpipeline.scene import DetectorScheduler, Scene, SceneDetector


def run_speed_candidate(
    sets: dict[str, list[tuple[int, np.ndarray]]],
    model: str,
    size: int,
    schedule: str,
    pose_stable: float = 0.0,
    threads: int | None = None,
    max_skip_frames: int = 2,
    max_skip_ms: int = 450,
    warm_up: int = 2,
) -> dict:
    if threads:
        cv2.setNumThreads(threads)
    detector = SceneDetector(model, size)
    if warm_up:
        detector.warm_up(warm_up)
    poses = PoseEstimator(warm=2)
    faces = FaceReader()
    old_stable = room_mod.POSE_STABLE
    room_mod.POSE_STABLE = pose_stable
    gallery = {1: np.random.default_rng(0).normal(size=(1, 128)).astype(np.float32)}
    results = {}
    try:
        for name, frames in sets.items():
            # Short warm-up on this clip size/shape
            w_sched = DetectorScheduler(
                schedule, max_skip_frames=max_skip_frames, max_skip_ms=max_skip_ms
            )
            w_scene = Scene(detector, "warm", source="video", scheduler=w_sched)
            w_room = Room("warm", poses, faces, lambda: gallery)
            for t_ms, img in frames[:5]:
                seen = w_scene.observe(img, t_ms, hints=w_room.scheduler_hints())
                w_room.observe(seen, img)
            w_room.close()

            scheduler = DetectorScheduler(
                schedule, max_skip_frames=max_skip_frames, max_skip_ms=max_skip_ms
            )
            scene = Scene(detector, f"bench-{name}", source="video", scheduler=scheduler)
            room = Room(f"bench-{name}", poses, faces, lambda: gallery)
            totals, det_ms, pose_ms, trk_ms = [], [], [], []
            det_runs = pose_runs = 0
            rss_before = _rss_mb()
            cpu_before, wall_before = time.process_time(), time.perf_counter()
            for t_ms, img in frames:
                t0 = time.perf_counter()
                seen = scene.observe(img, t_ms, hints=room.scheduler_hints())
                upd = room.observe(seen, img)
                totals.append((time.perf_counter() - t0) * 1000)
                if seen.detector_ran:
                    det_runs += 1
                    det_ms.append(seen.inference_ms)
                m = upd.view["metrics"]
                pose_runs += m.get("poses", 0)
                pose_ms.append(m["pose_ms"])
                trk_ms.append(m["tracking_ms"])
            wall = time.perf_counter() - wall_before
            cpu = time.process_time() - cpu_before
            room.close()
            results[name] = {
                "frames": len(frames),
                "fps": round(len(frames) / wall, 2),
                "detector_freq": round(det_runs / max(len(frames), 1), 3),
                "pose_per_frame": round(pose_runs / max(len(frames), 1), 3),
                "total_ms": _spread(totals),
                "detector_ms_when_run": _spread(det_ms) if det_ms else None,
                "tracking_ms": _spread(trk_ms),
                "pose_ms": _spread(pose_ms),
                "cpu_cores_busy": round(cpu / max(wall, 1e-6), 2),
                "rss_mb_before": round(rss_before, 1),
                "rss_mb_after": round(_rss_mb(), 1),
            }
    finally:
        room_mod.POSE_STABLE = old_stable
        poses.close()
    return results


def run_accuracy_subset(
    root: Path,
    model: str,
    size: int,
    schedule: str,
    pose_stable: float = 0.0,
    rate: float = 10.0,
    max_skip_frames: int = 2,
    max_skip_ms: int = 450,
    clip_limit: int = 20,
) -> dict:
    """Measure presence P/R, posture macro F1, lying F1, arrival delay and ID switches on dev."""
    detector = SceneDetector(model, size)
    detector.warm_up(1)
    poses = PoseEstimator(warm=1)
    faces = FaceReader()
    old_stable = room_mod.POSE_STABLE
    room_mod.POSE_STABLE = pose_stable

    det_runs = total_frames = pose_runs = 0
    arrival_delays: list[float] = []
    # Quick tracking check on dev CAVIAR clips (ID switches + arrival delay + observed box recall)
    id_switches = 0
    caviar_tp = caviar_fp = caviar_fn = 0
    posture_rows = []
    try:
        for rel_path, labels_name in CAVIAR["dev"]:
            truth = caviar_truth(root / Path(rel_path).parent / labels_name)
            sched = DetectorScheduler(
                schedule, max_skip_frames=max_skip_frames, max_skip_ms=max_skip_ms
            )
            scene = Scene(detector, "eval", source="video", scheduler=sched)
            room = Room(rel_path, poses, faces)
            first_truth_ms: dict[int, int] = {}
            first_match_ms: dict[int, int] = {}
            last_track_for_obj: dict[int, int] = {}
            for t_ms, img in video_images(root / rel_path, rate):
                seen = scene.observe(img, t_ms, hints=room.scheduler_hints())
                upd = room.observe(seen, img)
                total_frames += 1
                det_runs += int(seen.detector_ran)
                pose_runs += upd.view["metrics"].get("poses", 0)
                real = truth.get(round(t_ms * 25 / 1000))
                if real is None:
                    continue
                care = {i: b for i, b in real.items() if b[3] - b[1] >= 48}
                for oid in care:
                    first_truth_ms.setdefault(oid, t_ms)
                # IMPORTANT: Only count FRESH observed tracks, never predicted-only boxes.
                observed = {
                    t["track_id"]: tuple(t["bbox"]) for t in upd.view["tracks"] if t["observed"]
                }
                if seen.detector_ran:
                    from cvpipeline.scene import overlap

                    matched_gt = set()
                    matched_tr = set()
                    for oid, gbox in care.items():
                        best_tid, best_iou = None, 0.5
                        for tid, pbox in observed.items():
                            if tid in matched_tr:
                                continue
                            iou = overlap(gbox, pbox)
                            if iou >= best_iou:
                                best_iou, best_tid = iou, tid
                        if best_tid is not None:
                            matched_gt.add(oid)
                            matched_tr.add(best_tid)
                            first_match_ms.setdefault(oid, t_ms)
                            if oid in last_track_for_obj and last_track_for_obj[oid] != best_tid:
                                id_switches += 1
                            last_track_for_obj[oid] = best_tid
                    caviar_tp += len(matched_gt)
                    caviar_fp += len(observed) - len(matched_tr)
                    caviar_fn += len(care) - len(matched_gt)
            for oid, start_ms in first_truth_ms.items():
                if oid in first_match_ms:
                    arrival_delays.append(first_match_ms[oid] - start_ms)
            room.close()

        # Posture & presence subset across dev GMDCSA24 (evenly spaced)
        clips = [c for c in posture_clips(root, "dev") if c[0].startswith("gmdcsa24/")]
        step = max(1, len(clips) // max(1, clip_limit))
        subset = clips[::step][:clip_limit]
        for _name, _scenario, rel_path, spans, fps in subset:
            sched = DetectorScheduler(
                schedule, max_skip_frames=max_skip_frames, max_skip_ms=max_skip_ms
            )
            scene = Scene(detector, "eval", source="video", scheduler=sched)
            room = Room(rel_path, poses, faces)
            played = []
            for t_ms, img in video_images(root / rel_path, rate, fps):
                seen = scene.observe(img, t_ms, hints=room.scheduler_hints())
                upd = room.observe(seen, img)
                total_frames += 1
                det_runs += int(seen.detector_ran)
                pose_runs += upd.view["metrics"].get("poses", 0)
                played.append((t_ms, seen, upd.view))
            room.close()
            durs = durations(played, rate)
            for (t_ms, _seen, view), dur in zip(played, durs, strict=True):
                sec = t_ms / 1000
                label = next(
                    (state for state, a, b in spans if a <= sec < b),
                    None,
                )
                if label is None:
                    continue
                if label == "floor":
                    label = "lying"
                shown = view["tracks"]
                if not shown:
                    posture_rows.append((label, None, dur, 0))
                else:
                    largest = max(
                        shown,
                        key=lambda t: (t["bbox"][2] - t["bbox"][0]) * (t["bbox"][3] - t["bbox"][1]),
                    )
                    posture_rows.append((label, largest["posture"]["state"], dur, len(shown)))
    finally:
        room_mod.POSE_STABLE = old_stable
        poses.close()

    # Compute presence & posture metrics
    classes = ("sitting", "standing", "walking", "lying")
    tp_s = fp_s = fn_s = 0.0
    per_cls = {}
    for cls in classes:
        tp = sum(d for truth, pred, d, _ in posture_rows if truth == cls and pred == cls)
        fp = sum(d for truth, pred, d, _ in posture_rows if truth != cls and pred == cls)
        fn = sum(d for truth, pred, d, _ in posture_rows if truth == cls and pred != cls)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_cls[cls] = round(f1, 4)
    for _truth, _pred, d, n_shown in posture_rows:
        if n_shown >= 1:
            tp_s += d
            fp_s += d * max(0, n_shown - 1)
        else:
            fn_s += d
    pres_p = tp_s / (tp_s + fp_s) if (tp_s + fp_s) else 0.0
    pres_r = tp_s / (tp_s + fn_s) if (tp_s + fn_s) else 0.0
    box_p = caviar_tp / (caviar_tp + caviar_fp) if (caviar_tp + caviar_fp) else 0.0
    box_r = caviar_tp / (caviar_tp + caviar_fn) if (caviar_tp + caviar_fn) else 0.0
    return {
        "clips_posture": len(subset),
        "detector_freq": round(det_runs / max(total_frames, 1), 3),
        "pose_per_frame": round(pose_runs / max(total_frames, 1), 3),
        "presence_precision": round(pres_p, 4),
        "presence_recall": round(pres_r, 4),
        "box_precision_fresh_only": round(box_p, 4),
        "box_recall_fresh_only": round(box_r, 4),
        "id_switches": id_switches,
        "arrival_delay_ms_median": (
            round(statistics.median(arrival_delays), 1) if arrival_delays else None
        ),
        "posture_macro_f1": round(float(np.mean(list(per_cls.values()))), 4),
        "lying_f1": per_cls["lying"],
        "class_f1": per_cls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("footage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--with-accuracy", action="store_true")
    parser.add_argument("--clip-limit", type=int, default=20)
    args = parser.parse_args()

    candidates = [
        ("dfine_n_512_always", "dfine_n", 512, "always", 0.0, None),
        ("dfine_n_512_every2", "dfine_n", 512, "every_2", 0.0, None),
        ("dfine_n_512_every3", "dfine_n", 512, "every_3", 0.0, None),
        ("dfine_n_512_motion", "dfine_n", 512, "motion", 0.0, None),
        ("dfine_n_512_uncertainty", "dfine_n", 512, "uncertainty", 0.0, None),
        ("dfine_n_512_adaptive", "dfine_n", 512, "adaptive", 0.0, None),
        ("dfine_n_512_adaptive_pose1s", "dfine_n", 512, "adaptive", 1.0, None),
        ("dfine_n_416_always", "dfine_n", 416, "always", 0.0, None),
        ("dfine_n_416_adaptive", "dfine_n", 416, "adaptive", 0.0, None),
    ]

    sets = footage(args.footage, args.frames)
    report = {
        "load_start": _load(),
        "frames_per_set": args.frames,
        "candidates": {},
    }
    for name, model, size, sched, pose_stable, threads in candidates:
        print(f"Running speed: {name}...", flush=True)
        entry = {
            "model": model,
            "input_size": size,
            "schedule": sched,
            "pose_stable_s": pose_stable,
            "speed": run_speed_candidate(sets, model, size, sched, pose_stable, threads),
        }
        if args.with_accuracy:
            print(f"Running dev accuracy: {name}...", flush=True)
            entry["dev_accuracy"] = run_accuracy_subset(
                args.footage, model, size, sched, pose_stable, clip_limit=args.clip_limit
            )
        report["candidates"][name] = entry
        two = entry["speed"]["two"]
        print(
            f"  two-person: {two['fps']} FPS | p50={two['total_ms']['median']}ms "
            f"p95={two['total_ms']['p95']}ms | det_freq={two['detector_freq']} "
            f"| pose/f={two['pose_per_frame']}",
            flush=True,
        )
    report["load_end"] = _load()
    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
