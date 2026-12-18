"""Activity models built from independent options, so each change can be measured alone.

A Config with every option at its default is the product: the same features, classifier, cutoff
and clip decision as cvpipeline.activity.train(). Each option changes one thing:

    handed      none | canonical (the busier hand is always called the right) | augment (also
                learn from the mirror image of every training window)
    angles      add elbow bend, upper-arm lift and head tilt, which change less with the camera's
                angle than positions in the picture
    temporal    add where each wrist, forearm and the head are in each quarter of the window,
                relative to the window's average: the order and direction of the movement
    cutoffs     product (one cutoff, at most 0.8) | extended (one cutoff, up to 0.95) |
                per_class (one per activity, sharing the same false-alarm budget)
    novelty     product (like anything recorded) | class (like the named activity's own clips)
    aggregate   vote (most windows must agree) | mean (average the windows' probabilities)

The style model is never involved: it keeps reading features.windows().
"""

from dataclasses import dataclass, fields, replace

import numpy as np

import cvpipeline.features as F
from cvpipeline.classifier import (
    CUTOFFS,
    MIN_CLIPS,
    STRICT,
    UNSURE,
    Classifier,
    Example,
    Prediction,
    folds,
    single_session_labels,
)
from cvpipeline.landmarks import ELBOWS, NOSE, SHOULDERS, WRISTS

MAX_FALSE_ALARMS = 0.05  # as in cvpipeline.activity
EXTENDED_CUTOFFS = CUTOFFS + [0.85, 0.9, 0.95]
EARS = (7, 8)

ANGLE_SIGNALS = ["head_tilt", "left_bend", "left_lift", "right_bend", "right_lift"]
TEMPORAL_SIGNALS = ["head_y"] + [
    f"{side}_{part}_{axis}"
    for side in ("left", "right")
    for part in ("wrist", "forearm")
    for axis in ("x", "y")
]
QUARTERS = 4


@dataclass(frozen=True)
class Config:
    handed: str = "none"
    angles: bool = False
    temporal: bool = False
    cutoffs: str = "product"
    novelty: str = "product"
    aggregate: str = "vote"

    @property
    def name(self) -> str:
        parts = []
        for field in fields(self):
            value = getattr(self, field.name)
            if value != field.default:
                parts.append(field.name if value is True else f"{field.name}={value}")
        return "+".join(parts) or "baseline"

    @classmethod
    def parse(cls, name: str) -> "Config":
        if name == "baseline":
            return cls()
        options = {}
        for part in name.split("+"):
            key, _, value = part.partition("=")
            options[key] = value or True
        return cls(**options)

    @property
    def signals(self) -> list[str]:
        return F.SIGNALS + (ANGLE_SIGNALS if self.angles else [])

    @property
    def feature_names(self) -> list[str]:
        names = [f"{s}:{stat}" for s in self.signals for stat in F.STATISTICS]
        if self.temporal:
            names += [f"{s}:q{k}" for s in TEMPORAL_SIGNALS for k in range(QUARTERS)]
        return names


# Describing movement


def _angle_signals(track: F.Track) -> np.ndarray:
    """ANGLE_SIGNALS at the track's own frames."""
    body = track.pose[:, :, :2] * np.array([track.aspect, 1.0])
    seen = track.pose[:, :, 3] >= F.VISIBLE

    def point(index: int) -> np.ndarray:
        return np.where(seen[:, index, None], body[:, index], np.nan)

    shoulders = [point(i) for i in SHOULDERS]
    widths = np.linalg.norm(shoulders[0] - shoulders[1], axis=1)
    unit = max(float(np.nanmedian(widths)), 1e-3) if not np.isnan(widths).all() else np.nan
    left_ear, right_ear = (point(i) for i in EARS)
    ears = np.where(
        np.isnan(left_ear),
        right_ear,
        np.where(np.isnan(right_ear), left_ear, (left_ear + right_ear) / 2),
    )
    columns = [(point(NOSE)[:, 1] - ears[:, 1]) / unit]  # nose below the ears: head tipped down
    for side in (0, 1):
        shoulder, elbow, wrist = shoulders[side], point(ELBOWS[side]), point(WRISTS[side])
        upper, fore = shoulder - elbow, wrist - elbow
        lengths = np.linalg.norm(upper, axis=1) * np.linalg.norm(fore, axis=1)
        bend = (upper * fore).sum(axis=1) / np.maximum(lengths, 1e-9)  # 1 folded, -1 straight
        arm = elbow - shoulder
        lift = arm[:, 1] / np.maximum(np.linalg.norm(arm, axis=1), 1e-9)  # 1 hanging, -1 raised
        columns += [bend, lift]
    return np.stack(columns, axis=1)


def _signals(track: F.Track, config: Config) -> np.ndarray | None:
    signals = F._signals(track)
    if signals is None or not config.angles:
        return signals
    return np.concatenate([signals, F._resample(track.times, _angle_signals(track))], axis=1)


TEMPORAL_COLUMNS = [F.SIGNALS.index(s) for s in TEMPORAL_SIGNALS]


def _describe(signals: np.ndarray, config: Config) -> np.ndarray | None:
    described = F._describe(signals)
    if described is None or not config.temporal:
        return described
    shape = []
    for column in signals[:, TEMPORAL_COLUMNS].T:
        present = ~np.isnan(column)
        if present.mean() < 0.3:
            shape.append(np.zeros(QUARTERS))
            continue
        index = np.arange(len(column))
        filled = np.interp(index, index[present], column[present])
        shape.append([part.mean() - filled.mean() for part in np.array_split(filled, QUARTERS)])
    return np.concatenate([described, np.ravel(shape)])


def _starts(total: int) -> list[int]:
    size, step = round(F.WINDOW * F.RATE), round(F.STEP * F.RATE)
    if total < size:
        return [0] if total >= round(F.MIN_WINDOW * F.RATE) else []
    return list(range(0, total - size + 1, step))


def windows(track: F.Track, config: Config) -> np.ndarray:
    """Like features.windows(), with the config's features."""
    signals = _signals(track, config)
    if signals is None:
        return np.empty((0, 0))
    size = round(F.WINDOW * F.RATE)
    found = [_describe(signals[s : s + size], config) for s in _starts(len(signals))]
    found = [f for f in found if f is not None]
    if not found:
        return np.empty((0, 0))
    return _handed(np.array(found), config)


def latest(track: F.Track, config: Config) -> np.ndarray | None:
    """Like features.latest(), with the config's features."""
    recent = track.times > track.times[-1] - F.WINDOW
    cut = F.Track(track.times[recent], track.pose[recent], track.hands[recent], track.aspect)
    signals = _signals(cut, config)
    if signals is None or len(signals) < round(F.MIN_WINDOW * F.RATE):
        return None
    found = _describe(signals, config)
    return None if found is None else _handed(found[None], config)[0]


# Left and right


def mirror_plan(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Where each feature of the mirror image comes from, and its sign."""
    where = {name: i for i, name in enumerate(names)}
    order, sign = [], []
    for name in names:
        signal, stat = name.split(":")
        partner = signal.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        flips = signal.endswith("_x")
        source = {"low": "high", "high": "low"}.get(stat, stat) if flips else stat
        order.append(where[f"{partner}:{source}"])
        sign.append(-1.0 if flips and (stat in ("mean", "low", "high") or stat[0] == "q") else 1.0)
    return np.array(order), np.array(sign)


def mirror(features: np.ndarray, names: list[str]) -> np.ndarray:
    """The features of the mirror image: left and right swap, sideways positions flip."""
    if not len(features):
        return features
    order, sign = mirror_plan(names)
    return features[:, order] * sign


def busier_left(features: np.ndarray, names: list[str]) -> np.ndarray:
    """For each window, whether the person's left hand moves more than their right."""
    where = {name: i for i, name in enumerate(names)}

    def busy(side: str) -> np.ndarray:
        return sum(
            features[:, where[f"{side}_wrist_{axis}:deviation"]]
            + features[:, where[f"{side}_wrist_{axis}:speed"]] / 4
            for axis in ("x", "y")
        )

    return busy("left") > busy("right")


def _handed(features: np.ndarray, config: Config) -> np.ndarray:
    if config.handed != "canonical":
        return features
    names = config.feature_names
    flip = busier_left(features, names)
    return np.where(flip[:, None], mirror(features, names), features)


# Training and deciding


class Model:
    """A trained classifier with the config's rules for when to name an activity.

    Has what LiveRecognizer uses: predict(), background and cutoff.
    """

    def __init__(self, classifier: Classifier, cutoffs: dict[str, float], config: Config):
        self.classifier = classifier
        self.cutoffs = cutoffs
        self.config = config
        self.background = classifier.background
        self.cutoff = min(cutoffs.values())

    def predict(self, x: np.ndarray) -> list[Prediction]:
        return [
            _decide(p, self.cutoffs, self.config, self.background)
            for p in self.classifier.predict(x)
        ]


def _decide(
    raw: Prediction, cutoffs: dict[str, float], config: Config, background: set[str]
) -> Prediction:
    """What one window says, from a prediction made with no cutoff."""
    best = max(raw.scores, key=raw.scores.get)
    ok = raw.familiar
    if ok and config.novelty == "class" and best not in background:
        ok = raw.strangeness.get(best, 0.0) <= 1.0
    sure = ok and raw.confidence >= cutoffs.get(best, cutoffs["*"])
    return replace(raw, label=best if sure else UNSURE, familiar=ok)


def clip_decision(
    raw: list[Prediction], cutoffs: dict[str, float], config: Config, background: set[str]
) -> str:
    """What a clip says, from its windows' predictions made with no cutoff."""
    if config.aggregate == "vote":
        said = [_decide(p, cutoffs, config, background).label for p in raw]
        label, votes = max(((s, said.count(s)) for s in set(said)), key=lambda item: item[1])
        return label if votes > len(said) / 2 else UNSURE
    labels = list(raw[0].scores)
    total = np.zeros(len(labels))
    for p in raw:
        if _decide(p, {"*": 0.0}, config, background).familiar:
            total += [p.scores[name] for name in labels]
    mean = total / len(raw)
    best = labels[int(mean.argmax())]
    if best in background:
        return best
    return best if mean.max() >= cutoffs.get(best, cutoffs["*"]) else UNSURE


def _fit(examples: list[Example], config: Config) -> Classifier:
    if config.handed == "augment":
        names = config.feature_names
        examples = [
            replace(e, features=np.concatenate([e.features, mirror(e.features, names)]))
            for e in examples
        ]
    classifier = Classifier(examples, cutoff=0, caution=STRICT)
    return classifier


Results = list[tuple[Example, list[Prediction]]]


def cross_validate(examples: list[Example], by_session: bool, config: Config) -> Results:
    labels = sorted({e.label for e in examples})
    groups = [e.session if by_session else i for i, e in enumerate(examples)]
    results = []
    for held_out in folds(examples, groups, labels):
        kept = [e for e, g in zip(examples, groups, strict=True) if g not in held_out]
        classifier = _fit(kept, config)
        results += [
            (e, classifier.predict(e.features))  # cutoff 0: only the unfamiliar are unsure
            for e, g in zip(examples, groups, strict=True)
            if g in held_out
        ]
    return results


def _count(results: Results, cutoffs: dict[str, float], config: Config) -> tuple[int, int]:
    background = {e.label for e, _ in results if e.background}
    hits = alarms = 0
    for example, raw in results:
        said = clip_decision(raw, cutoffs, config, background)
        if example.background:
            alarms += said not in background | {UNSURE}
        else:
            hits += said == example.label
    return hits, alarms


def choose_cutoffs(results: Results, config: Config, budget: float) -> dict[str, float]:
    grid = CUTOFFS if config.cutoffs == "product" else EXTENDED_CUTOFFS
    if config.cutoffs in ("product", "extended"):
        # The product's rule: the strictest cutoff costing almost no recognition, within budget.
        options = [(c, *_count(results, {"*": c}, config)) for c in grid]
        allowed = [o for o in options if o[2] <= budget]
        if not allowed:
            return {"*": grid[-1]}
        most = max(hits for _, hits, _ in allowed)
        return {"*": max(c for c, hits, _ in allowed if hits >= 0.95 * most)}

    # One cutoff per activity: start strict everywhere, and keep loosening whichever activity
    # gains the most recognitions (by any number of steps) while the shared budget holds; on a
    # tie, the move costing fewer false alarms, then the stricter one.
    activities = sorted({e.label for e, _ in results if not e.background})
    position = dict.fromkeys(activities, len(grid) - 1)

    def cutoffs_at(where: dict[str, int]) -> dict[str, float]:
        return {"*": grid[-1], **{name: grid[i] for name, i in where.items()}}

    hits, _ = _count(results, cutoffs_at(position), config)
    while True:
        best = None
        for name in activities:
            for looser in range(position[name] - 1, -1, -1):
                trial = {**position, name: looser}
                found_hits, found_alarms = _count(results, cutoffs_at(trial), config)
                if found_alarms > budget or found_hits <= hits:
                    continue
                rank = (found_hits, -found_alarms, looser)
                if best is None or rank > best[0]:
                    best = (rank, trial)
        if best is None:
            return cutoffs_at(position)
        (hits, _, _), position = best


def train(examples: list[Example], config: Config) -> tuple[Model, dict]:
    """Like activity.train(): leave out labels short of clips, cross-validate by session, choose
    the cutoffs, then train on everything."""
    usable = [e for e in examples if len(e.features)]
    counts = {name: sum(e.label == name for e in usable) for name in {e.label for e in usable}}
    usable = [e for e in usable if counts[e.label] >= MIN_CLIPS]
    by_session = not single_session_labels(usable)
    results = cross_validate(usable, by_session, config)
    backgrounds = sum(e.background for e in usable)
    budget = MAX_FALSE_ALARMS * backgrounds
    cutoffs = choose_cutoffs(results, config, budget)
    # What each single cutoff would have cost and gained on the training data's own held-out
    # sessions: the evidence the cutoff was chosen on.
    options = [[c, *_count(results, {"*": c}, config)] for c in EXTENDED_CUTOFFS]
    info = {
        "cutoffs": cutoffs,
        "budget": budget,
        "activity_clips": len(usable) - backgrounds,
        "options": options,
    }
    return Model(_fit(usable, config), cutoffs, config), info
