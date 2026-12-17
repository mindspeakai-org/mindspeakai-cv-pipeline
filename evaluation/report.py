"""Tables, with uncertainty, from result files written by benchmark.py and streams.py.

    uv run python evaluation/report.py clips evaluation/results/dev-*.json
    uv run python evaluation/report.py streams evaluation/results/streams-dev-*.json
    uv run python evaluation/report.py select evaluation/results/*dev-*.json   # PROTOCOL.md's rule
    uv run python evaluation/report.py failures evaluation/results/dev-baseline.json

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
from hmdb import ACTIVITIES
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
    if not np.isfinite(point):
        return point, np.nan, np.nan
    draws = [value(rng.choice(sources, size=len(sources))) for _ in range(RESAMPLES)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return point, float(low), float(high)


def show(found: tuple[float, float, float], scale: float = 100, digits: int = 1) -> str:
    if not np.isfinite(found[0]):
        return "undefined"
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
    baseline = next(
        (r for r in results if r["method"] == "baseline" and r.get("train_limit") is None),
        None,
    )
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
        limit = result.get("train_limit")
        label = result["method"] + (f" (limit {limit})" if limit else "")
        lines.append(f"### {label} ({condition}, {subset} clips)\n")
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
            if result["part"] != baseline["part"] or activities != baseline["activities"]:
                raise ValueError("Paired comparisons require the same split and activities")
            if _population(records) != _population(base):
                raise ValueError("Paired comparisons require the same clips")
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
        for role in ("background", "unknown"):
            auc = s[f"auroc_activity_vs_{role}"]
            value = "undefined" if auc is None else f"{auc:.3f}"
            lines.append(f"AUROC activity vs {role} {value}\n")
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
        other_hours = summarise_stream(records, activities)["other_hours"]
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
            f"{other_hours:.3f} h of other movement) | {s['wrong_activity']} "
            f"| {latency} | {pieces} "
            f"| {result['decision_ms']['median']:.0f} ms |"
        )
    return "\n".join(lines)


# The selection rule in PROTOCOL.md, applied mechanically to DEV results.
AREAS = {
    "calibration": ["cutoffs=extended", "cutoffs=per_class", "novelty=class", "aggregate=mean"],
    "handedness": ["handed=canonical", "handed=augment"],
    "angles": ["angles"],
    "temporal": ["temporal"],
    "pretrained (comparison only)": ["stgcn", "stgcn_and_motion"],
}
GUARD_POINTS = 0.02  # background or unknown false-alarm rate above the baseline's
GUARD_STREAM = 1.2  # joined-stream false alarms per hour, as a multiple of the baseline's
MARGIN = 0.01  # macro F1: to beat the baseline, or to count as tied with another option


def _usable_summary(result: dict, condition: str) -> dict | None:
    found = result["conditions"].get(condition)
    return found and found["summary"]["usable"]


def _rate(pair: list[int]) -> float:
    return pair[0] / pair[1] if pair[1] else 0.0


def _population(records: list[dict]) -> set[tuple]:
    population = {(r["clip"], r["source"], r["label"], r["usable"]) for r in records}
    if len({r["clip"] for r in records}) != len(records):
        raise ValueError("Duplicate clip in evaluation results")
    return population


def _development_runs(files: list[Path], *, streams: bool) -> dict[str, dict]:
    runs = {}
    population = None
    for path in files:
        result = json.loads(path.read_text())
        if not isinstance(result, dict) or result.get("part") != "dev":
            raise ValueError(f"{path}: selection requires part=dev")
        if result.get("activities") != ACTIVITIES:
            raise ValueError(f"{path}: incompatible activities")
        name = result.get("method")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}: missing method")
        if streams:
            if result.get("kind") != "joined" or "condition" not in result:
                raise ValueError(f"{path}: expected a joined stream with a condition")
            if result["condition"] != "full" or result.get("rules"):
                continue
        elif result.get("train_limit") is not None:
            continue  # Learning curves do not enter selection.
        else:
            if "full" not in result.get("conditions", {}):
                raise ValueError(f"{path}: missing full clip condition")
            for condition in result["conditions"].values():
                if "outcomes" in condition:
                    actual = _population(condition["outcomes"])
                    if population is not None and actual != population:
                        raise ValueError(f"{path}: different DEV clips")
                    population = actual
        if name in runs:
            raise ValueError(f"{path}: duplicate DEV result for {name}")
        runs[name] = result
    return runs


def selection(clip_files: list[Path], stream_files: list[Path]) -> str:
    clips = _development_runs(clip_files, streams=False)
    joined = _development_runs(stream_files, streams=True)
    streams = {name: r["summary"]["false_alarms_per_hour"] for name, r in joined.items()}
    if "baseline" not in clips or "mirror" not in clips["baseline"]["conditions"]:
        raise ValueError("Selection needs baseline DEV clips with full and mirror conditions")

    def score(method: str, area: str) -> float | None:
        conditions = ["full", "mirror"] if area == "handedness" else ["full"]
        found = [_usable_summary(clips[method], c) for c in conditions] if method in clips else []
        return float(np.mean([s["macro_f1"] for s in found])) if all(found) and found else None

    lines = [
        "| Area | Option | DEV score | vs baseline | Background alarms | Unknown alarms "
        "| Stream alarms / h | Guards | Outcome |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    base = _usable_summary(clips["baseline"], "full")
    joining = []
    for area, options in AREAS.items():
        base_score = score("baseline", area)
        lines.append(
            f"| {area} | baseline | {base_score:.3f} | – "
            f"| {100 * _rate(base['background_false_alarms']):.1f}% "
            f"| {100 * _rate(base['unknown_false_alarms']):.1f}% "
            f"| {streams.get('baseline', float('nan')):.1f} | – | – |"
        )
        passing = []
        for option in options:
            found = score(option, area)
            if found is None:
                lines.append(f"| {area} | {option} | not run | | | | | | |")
                continue
            s = _usable_summary(clips[option], "full")
            failed = []
            for kind in ("background", "unknown"):
                key = f"{kind}_false_alarms"
                if _rate(s[key]) - _rate(base[key]) > GUARD_POINTS + 1e-9:
                    failed.append(kind)
            stream = streams.get(option)
            if option.startswith("stgcn"):
                stream_text = "n/a (clips only)"
            elif stream is None or "baseline" not in streams:
                stream_text, failed = "not run", [*failed, "stream not measured"]
            else:
                stream_text = f"{stream:.1f}"
                if stream > GUARD_STREAM * streams["baseline"] + 1e-9:
                    failed.append("stream")
            if not failed:
                passing.append((option, found))
            lines.append(
                f"| {area} | {option} | {found:.3f} | {found - base_score:+.3f} "
                f"| {100 * _rate(s['background_false_alarms']):.1f}% "
                f"| {100 * _rate(s['unknown_false_alarms']):.1f}% | {stream_text} "
                f"| {'pass' if not failed else 'fail: ' + ', '.join(failed)} | |"
            )
        if not passing:
            lines.append(f"| {area} | | | | | | | | no option passes the guards |")
            continue
        best = max(f for _, f in passing)
        tied = [(o, f) for o, f in passing if best - f <= MARGIN + 1e-9]
        simplest = min(o.count("+") for o, _ in tied)
        simple = [(o, f) for o, f in tied if o.count("+") == simplest]
        option, found = max(simple, key=lambda x: x[1])
        if area.startswith("pretrained"):
            verdict = f"{option}: comparison only"
        elif found - base_score > MARGIN + 1e-9:
            verdict = f"{option} joins the combination"
            joining.append(option)
        else:
            verdict = f"{option}: within {MARGIN} of the baseline, not joining"
        lines.append(f"| {area} | | | | | | | | {verdict} |")
    lines.append(f"\nCombination: {'+'.join(joining) if joining else 'none (keep the baseline)'}")
    return "\n".join(lines)


def failures(file: Path, subset: str) -> str:
    """Where activity clips are lost, as recorded: one table per way of grouping them."""
    result = json.loads(file.read_text())
    activities = result["activities"]
    records = [
        r
        for r in result["conditions"]["full"]["outcomes"]
        if r["role"] == "activity" and (subset == "all" or r["usable"])
    ]
    stages = ["no_windows", "rejected_but_right", "rejected_and_wrong", "wrong_activity", "correct"]

    def stage(r: dict) -> str:
        if not r["windows"]:
            return "no_windows"
        if r["said"] == r["label"]:
            return "correct"
        if r["said"] != NONE:
            return "wrong_activity"
        return "rejected_but_right" if r["closed"] == r["label"] else "rejected_and_wrong"

    lines = []
    for key in ("label", "view", "body", "hand", "usable"):
        lines.append(
            f"| {key} | clips | closed-set right | "
            + " | ".join(stages)
            + " |\n"
            + "|---" * (len(stages) + 3)
            + "|"
        )
        for value in sorted({str(r[key]) for r in records}):
            own = [r for r in records if str(r[key]) == value]
            seen = [r for r in own if r["windows"]]
            right = sum(r["closed"] == r["label"] for r in seen) / len(seen) if seen else 0.0
            counts = [sum(stage(r) == s for r in own) for s in stages]
            lines.append(
                f"| {value} | {len(own)} | {100 * right:.0f}% | "
                + " | ".join(str(c) for c in counts)
                + " |"
            )
        lines.append("")
    called = {}
    for r in records:
        if r["windows"]:
            said = r["closed"] if r["closed"] in activities else "background"
            called.setdefault(r["label"], {}).setdefault(said, 0)
            called[r["label"]][said] += 1
    columns = [*activities, "background"]
    lines.append(
        "| Actual \\ closed-set | "
        + " | ".join(columns)
        + " |\n"
        + "|---" * (len(columns) + 1)
        + "|"
    )
    for label in activities:
        row = called.get(label, {})
        lines.append(f"| {label} | " + " | ".join(str(row.get(c, 0)) for c in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["clips", "streams", "confusion", "select", "failures"])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--subset", default="usable", choices=["usable", "all"])
    parser.add_argument("--condition", default="full")
    args = parser.parse_args()
    if args.kind == "clips":
        print(clips_report(args.files, args.subset, args.condition))
    elif args.kind == "confusion":
        print(confusion(args.files[0], args.subset, args.condition))
    elif args.kind == "select":
        found = [f for f in args.files if not f.name.startswith("streams-")]
        print(selection(found, [f for f in args.files if f.name.startswith("streams-")]))
    elif args.kind == "failures":
        print(failures(args.files[0], args.subset))
    else:
        print(streams_report(args.files))


if __name__ == "__main__":
    main()
