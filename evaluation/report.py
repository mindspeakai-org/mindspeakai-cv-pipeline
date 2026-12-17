"""Tables, with uncertainty, from result files written by benchmark.py and streams.py.

    uv run python evaluation/report.py clips evaluation/results/dev-*.json
    uv run python evaluation/report.py streams evaluation/results/streams-dev-*.json

Intervals are 95% bootstrap intervals that resample whole source videos (clips from one source
share a person and a scene, so resampling clips would understate the uncertainty). "vs baseline"
resamples the same sources for both, so it is the uncertainty of the difference itself.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from benchmark import NONE, summarise
from streams import summarise as summarise_stream

RESAMPLES = 2000


def bootstrap(
    records: list[dict], metric: Callable[[list[dict]], float], other: list[dict] | None = None
) -> tuple[float, float, float]:
    """The metric, and a 95% interval from resampling sources. With other: of the difference."""
    sources = sorted({r["source"] for r in records})
    by_source = {s: [] for s in sources}
    for r in records:
        by_source[r["source"]].append(r)
    other_by = {s: [] for s in sources}
    for r in other or []:
        other_by.setdefault(r["source"], []).append(r)

    def value(chosen) -> float:
        mine = [r for s in chosen for r in by_source[s]]
        found = metric(mine)
        if other is None:
            return found
        return found - metric([r for s in chosen for r in other_by[s]])

    rng = np.random.default_rng(0)
    point = value(sources)
    draws = [value(rng.choice(sources, size=len(sources))) for _ in range(RESAMPLES)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return point, float(low), float(high)


def show(found: tuple[float, float, float], scale: float = 100, digits: int = 1) -> str:
    point, low, high = (x * scale for x in found)
    return f"{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def clip_metrics(activities: list[str]) -> dict[str, Callable[[list[dict]], float]]:
    def rate(role: str) -> Callable[[list[dict]], float]:
        def found(records: list[dict]) -> float:
            own = [r for r in records if r["role"] == role]
            return sum(r["said"] != NONE for r in own) / len(own) if own else np.nan

        return found

    return {
        "macro F1": lambda r: summarise(r, activities)["macro_f1"],
        "recall": lambda r: summarise(r, activities)["recall"],
        "closed-set": lambda r: summarise(r, activities)["closed_set_accuracy"],
        "background alarms": rate("background"),
        "unknown alarms": rate("unknown"),
    }


def clips_report(files: list[Path], subset: str, condition: str) -> str:
    results = [json.loads(f.read_text()) for f in files]
    baseline = next((r for r in results if r["method"] == "baseline"), None)
    lines = []
    for result in results:
        if condition not in result["conditions"]:
            continue
        records = result["conditions"][condition]["outcomes"]
        if subset == "usable":
            records = [r for r in records if r["usable"]]
        activities = result["activities"]
        metrics = clip_metrics(activities)
        counts = {
            role: sum(r["role"] == role for r in records)
            for role in ("activity", "background", "unknown")
        }
        sources = len({r["source"] for r in records})
        cutoffs = [t["cutoffs"] for t in result["trained"]]
        lines.append(f"### {result['method']} ({condition}, {subset} clips)\n")
        lines.append(
            f"{counts['activity']} activity, {counts['background']} background and "
            f"{counts['unknown']} unknown clips from {sources} source videos. Cutoffs: {cutoffs}\n"
        )
        lines.append("| Metric (%) | Value [95% CI] | vs baseline [95% CI] |\n|---|---|---|")
        base = None
        if baseline and baseline is not result and condition in baseline["conditions"]:
            base = baseline["conditions"][condition]["outcomes"]
            if subset == "usable":
                base = [r for r in base if r["usable"]]
        for name, metric in metrics.items():
            scale = 1 if name == "macro F1" else 100
            digits = 3 if name == "macro F1" else 1
            diff = show(bootstrap(records, metric, base), scale, digits) if base else "–"
            lines.append(f"| {name} | {show(bootstrap(records, metric), scale, digits)} | {diff} |")
        s = summarise(records, activities)
        lines.append("\n| Activity | Clips | Precision | Recall | F1 |\n|---|---|---|---|---|")
        for name, c in s["per_class"].items():
            lines.append(
                f"| {name} | {c['clips']} | {100 * c['precision']:.1f} | {100 * c['recall']:.1f} "
                f"| {c['f1']:.3f} |"
            )
        lines.append(f"\nActivity clips: {s['activity_stages']}")
        lines.append(
            f"AUROC activity vs background {s['auroc_activity_vs_background'] or 0:.3f}, "
            f"vs unknown {s['auroc_activity_vs_unknown'] or 0:.3f}\n"
        )
    return "\n".join(lines)


def confusion(file: Path, subset: str, condition: str) -> str:
    result = json.loads(file.read_text())
    records = result["conditions"][condition]["outcomes"]
    if subset == "usable":
        records = [r for r in records if r["usable"]]
    table = summarise(records, result["activities"])["confusion"]
    reported = list(next(iter(table.values())))
    lines = [
        "| Actual \\ said | " + " | ".join(reported) + " |",
        "|---" * (len(reported) + 1) + "|",
    ]
    lines += [
        f"| {a} | " + " | ".join(str(row[r]) for r in reported) + " |" for a, row in table.items()
    ]
    return "\n".join(lines)


def streams_report(files: list[Path]) -> str:
    results = [json.loads(f.read_text()) for f in files]
    lines = [
        "| Method | Kind | Condition | Rules | Activities found [95% CI] | False alarms / hour "
        "[95% CI] | Wrong activity | Median latency (s) | Pieces per found | Decision |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        records, activities = result["records"], result["activities"]
        s = result["summary"]
        rules = ", ".join(f"{k}={v}" for k, v in (result.get("rules") or {}).items()) or "product"

        def recall(r, a=activities):
            return summarise_stream(r, a)["event_recall"]

        def alarms(r, a=activities):
            return summarise_stream(r, a)["false_alarms_per_hour"]

        latency = "–" if s["median_latency"] is None else f"{s['median_latency']:.2f}"
        pieces = "–" if s["pieces_per_found"] is None else f"{s['pieces_per_found']:.2f}"
        lines.append(
            f"| {result['method']} | {result['kind']} | {result['condition']} | {rules} "
            f"| {show(bootstrap(records, recall))} ({s['found']}/{s['activity_segments']}) "
            f"| {show(bootstrap(records, alarms), 1)} ({s['false_alarms']} in "
            f"{s['hours']:.2f} h) | {s['wrong_activity']} | {latency} | {pieces} "
            f"| {result['decision_ms']['median']:.0f} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["clips", "streams", "confusion"])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--subset", default="usable", choices=["usable", "all"])
    parser.add_argument("--condition", default="full")
    args = parser.parse_args()
    if args.kind == "clips":
        print(clips_report(args.files, args.subset, args.condition))
    elif args.kind == "confusion":
        print(confusion(args.files[0], args.subset, args.condition))
    else:
        print(streams_report(args.files))


if __name__ == "__main__":
    main()
