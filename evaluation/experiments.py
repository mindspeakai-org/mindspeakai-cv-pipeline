"""Run configurations side by side through human.py, and compare them in one table.

  uv run python evaluation/experiments.py FOOTAGE --plan plan.json --out-dir DIR [--parallel 2]
  uv run python evaluation/experiments.py --table DIR    # only rebuild the table

A plan names the split, the parts of human.py to run, and the experiments:

  {"split": "dev", "parts": "tracking,posture,identity", "threads": 3,
   "experiments": [{"name": "phase9a", "detector": "yolox_tiny@416",
                    "overrides": {"cvpipeline.pose.TURN_WIDE": 0},
                    "posture_folds": "DIR from posture_learning.py --save-folds"}, ...]}

Each experiment runs as its own process, writing DIR/NAME.json (an experiment whose file exists
is not run again), with its wall time, CPU time, peak memory and the machine's load beside it
in DIR/NAME.run.json. With --parallel above 1, experiments share the machine and their speeds
are not comparable: the table says so. `comparison.json` and `comparison.md` hold every
experiment's configuration and results.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cvpipeline.models import model_path

HERE = Path(__file__).parent
LICENCES = {  # of the weights' release, by model
    "yolox": "Apache-2.0 (YOLOX, Megvii)",
    "dfine": "Apache-2.0 (D-FINE)",
    "rtdetr": "Apache-2.0 (RT-DETRv2)",
    "pose": "Apache-2.0 (MediaPipe)",
}


def run(footage: Path, plan: dict, experiment: dict, out_dir: Path) -> None:
    name = experiment["name"]
    result = out_dir / f"{name}.json"
    if result.exists():
        return
    command = [
        sys.executable,
        str(HERE / "human.py"),
        str(footage),
        "--split",
        plan["split"],
        "--only",
        experiment.get("parts", plan["parts"]),
        "--out",
        str(result.with_suffix(".part")),
    ]
    if plan.get("threads"):
        command += ["--threads", str(plan["threads"])]
    if "detector" in experiment:
        command += ["--detector", experiment["detector"]]
    if experiment.get("min_confidence") is not None:
        command += ["--min-confidence", str(experiment["min_confidence"])]
    if experiment.get("posture_folds"):
        command += ["--posture-folds", experiment["posture_folds"]]
    for key, value in experiment.get("overrides", {}).items():
        command += ["--override", f"{key}={json.dumps(value)}"]
    load, started = os.getloadavg(), time.perf_counter()
    with open(out_dir / f"{name}.log", "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        _, status, usage = os.wait4(process.pid, 0)
    if os.waitstatus_to_exitcode(status) != 0:
        print(f"{name} failed: see {out_dir / f'{name}.log'}", file=sys.stderr)
        return
    result.with_suffix(".part").replace(result)
    (out_dir / f"{name}.run.json").write_text(
        json.dumps(
            {
                "experiment": experiment,
                "command": command,
                "wall_seconds": round(time.perf_counter() - started, 1),
                # This process's own, from wait4: experiments may run side by side
                "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 1),
                "cpu_measured": "wait4",
                "peak_memory_mb": round(usage.ru_maxrss / 1024),
                "load_at_start": [round(v, 2) for v in load],
                "load_at_end": [round(v, 2) for v in os.getloadavg()],
            },
            indent=2,
        )
        + "\n"
    )


def summary(result: dict, run: dict) -> dict:
    """The numbers compared, from one experiment's human.py output and run record."""
    found = {"name": run["experiment"]["name"], "detector": result["detector"]}
    found["overrides"] = result.get("overrides", {})
    posture = result.get("posture")
    if posture:
        for scope in ("supported", "total"):
            totals = posture[scope]
            if not totals.get("per_class"):
                continue
            people = totals["person_detection"]
            found[scope] = {
                "macro_f1": totals["macro_f1"],
                "f1": {k: v["f1"] for k, v in totals["per_class"].items()},
                "coverage": totals["coverage"],
                "unknown": totals["unknown_share"],
                "nobody": totals["nobody_share"],
                "accuracy_when_known": totals["accuracy_when_known"],
                "presence_precision": people["precision_seconds"],
                "presence_recall": people["recall_seconds"],
                "history_presence_recall": people.get("history_recall_seconds"),
                "false_person_seconds": people["extra_person_seconds"],
            }
        found["scenarios"] = {k: v["macro_f1"] for k, v in posture["scenarios"].items()}
    tracking = result.get("tracking")
    if tracking:
        tracks = tracking["total"]["tracks"]
        found["boxes"] = {
            k: tracks[k] for k in ("precision", "recall", "id_switches", "fragmentations", "idf1")
        }
    if result.get("identity"):
        found["mixed_segments"] = result["identity"]["total"]["mixed_segments"]
    found["speed_ms"] = result.get("speed", {})
    found["run"] = {k: run[k] for k in ("wall_seconds", "cpu_seconds", "peak_memory_mb")}
    if run.get("cpu_measured") != "wait4":  # earlier runs counted every finished child
        found["run"]["cpu_seconds"] = None
    found["load"] = [run["load_at_start"][0], run["load_at_end"][0]]
    found["models"] = _models(result["detector"]["model"], run["experiment"].get("posture_folds"))
    return found


def _models(detector: str, posture_folds: str | None) -> list[dict]:
    names = [detector, "pose"]
    found = []
    for name in names:
        path = model_path(name)
        family = next((k for k in LICENCES if name.startswith(k)), name)
        found.append(
            {
                "model": name,
                "megabytes": round(path.stat().st_size / 1e6, 1) if path.exists() else None,
                "licence": LICENCES.get(family, "see models.py"),
            }
        )
    if posture_folds:
        found.append({"model": f"learned posture ({posture_folds})", "licence": "trained here"})
    return found


def table(out_dir: Path, parallel: int = 1) -> None:
    rows = []
    for result_path in sorted(out_dir.glob("*.json")):
        run_path = result_path.with_suffix(".run.json")
        if result_path.name.endswith(".run.json") or result_path.stem == "comparison":
            continue
        if run_path.exists():
            rows.append(
                summary(json.loads(result_path.read_text()), json.loads(run_path.read_text()))
            )
    (out_dir / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "| Experiment | Detector | Presence P / R | False person s | Macro F1 (supported / all) "
        "| Sit / stand / walk / lie F1 | Coverage | Unknown | Nobody | Boxes P / R | ID sw / frag "
        "| Detector ms median / p95 | Pose ms p95 | CPU s | Peak MB |",
        "|---" * 15 + "|",
    ]
    for row in rows:
        s, t = row.get("supported", {}), row.get("total", {})
        main = s or t
        boxes = row.get("boxes", {})
        speed = row["speed_ms"]
        f1 = main.get("f1", {})
        lines.append(
            f"| {row['name']} | {row['detector']['model']}@{row['detector']['input_size']} "
            f"({row['detector']['min_confidence']}) "
            f"| {_f(main.get('presence_precision'))} / {_f(main.get('presence_recall'))} "
            f"| {_f(main.get('false_person_seconds'), 1)} "
            f"| {_f(s.get('macro_f1'))} / {_f(t.get('macro_f1'))} "
            f"| {' / '.join(_f(f1.get(k)) for k in ('sitting', 'standing', 'walking', 'lying'))} "
            f"| {_f(main.get('coverage'))} | {_f(main.get('unknown'))} | {_f(main.get('nobody'))} "
            f"| {_f(boxes.get('precision'))} / {_f(boxes.get('recall'))} "
            f"| {boxes.get('id_switches', '–')} / {boxes.get('fragmentations', '–')} "
            f"| {_f(speed.get('inference_ms', {}).get('median'), 1)} / "
            f"{_f(speed.get('inference_ms', {}).get('p95'), 1)} "
            f"| {_f(speed.get('pose_ms', {}).get('p95'), 1)} "
            f"| {_f(row['run']['cpu_seconds'], 0)} | {row['run']['peak_memory_mb']} |"
        )
    if parallel > 1:
        lines.append("\nExperiments ran side by side: their speeds are not comparable.")
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")


def _f(value, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("footage", type=Path, nargs="?")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--only", help="names of the experiments to run, comma-separated")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--table", type=Path, help="only rebuild the table in this folder")
    args = parser.parse_args()
    if args.table:
        table(args.table)
        return
    plan = json.loads(args.plan.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(args.only.split(",")) if args.only else None
    chosen = [e for e in plan["experiments"] if wanted is None or e["name"] in wanted]
    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(lambda e: run(args.footage, plan, e, args.out_dir), chosen))
    table(args.out_dir, args.parallel)


if __name__ == "__main__":
    main()
