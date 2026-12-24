"""Activities taught at home, for the Monitor page to recognise by what the video model sees.

Whoever lives there records an activity a few times, and everyday movement to tell it from. The
clips and their review are the Train page's own. `example` shows a clip to the video model as
monitoring shows it somebody (`video_actions.watch`), so what is learned here can be recognised
there. What is learned is a small layer of the home's own over that model's 600 answers
(`Activities`), as the one shipped for drinking and eating is. Nothing in it is written for one
activity or another: a new one is a few more clips.

A few clips from one home don't tell an activity from all else that people do. So `library` adds
clips of other activities, cut from films and kept as numbers, never pictures. One kind of them may
show the very activity being taught, and would teach that it is something else: `alike` finds
those, by teaching without each kind in turn and seeing whether its clips are then taken for what
is taught, and they are left out.

`teach` measures a model on clips it wasn't taught with, and `checks` says whether that was good
enough. Every model is kept as a version by `ActivityModels`, and none is used until somebody
switches it on; one that didn't do well enough takes a second, deliberate, yes. `interactions`
then tells what it says, once most of several looks agree.

It says what is done, never by whom: it isn't told who is in a clip, and no face is involved.
"""

import json
import uuid
from collections import Counter
from collections.abc import Hashable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .activity import MAX_FALSE_ALARMS, Report, train
from .classifier import DEFAULT_CUTOFF, MIN_CLIPS, UNSURE, Example, Prediction, clip_label
from .landmarks import ClipLandmarks
from .posture_train import ModelRegistry
from .video_actions import Head, VideoModel, squash, watch

NONE = "none"  # nothing taught is used
FEATURES = 2  # raise when what a clip is described with changes, so that older models are retaught
RECOGNISED = 0.6  # the share of an activity's clips that must be, for each of them
OTHER = "Other activities"  # what the library's clips are called
LIBRARY = Path(__file__).parent / "data" / "activity_library.npz"
MOMENTS = 4  # of each clip learned from, spread evenly: a long clip counts no more than a short one
ALPHA = 333.0  # how far the layer is held back from fitting its few clips: as the shipped one is
# The share of a kind of the library's clips that are taken for a taught activity when the layer
# was never told they are something else, and how sure it must be of each, for them to be that
# activity. Of other kinds 1 in 50 came this far, of the same kind 9 in 10
ALIKE, ALIKE_SURE = 0.3, 0.5


@dataclass(frozen=True)
class Activities:
    """What a home taught: a layer over the video model's answers, and how sure it must be."""

    head: Head  # its kinds are the activities, each kind of everyday movement, and OTHER
    background: frozenset[str]  # those of its kinds that are no activity
    cutoff: float

    def predict(self, seen: np.ndarray) -> list[Prediction]:
        """What each moment looks like: `seen` is (moments, 600), as `Answer.seen` is."""
        found = []
        for row in seen:
            scores = self.head.of(row)
            label, confidence = max(scores.items(), key=lambda score: score[1])
            if label in self.background:
                # Torn between two kinds of what is no activity is still certain it is none
                confidence = sum(scores[name] for name in self.background)
            said = label if confidence >= self.cutoff else UNSURE
            found.append(Prediction(said, confidence, scores, True))
        return found

    def to_dict(self) -> dict:
        return {
            "head": self.head.to_dict(),
            "background": sorted(self.background),
            "cutoff": self.cutoff,
        }

    @classmethod
    def from_dict(cls, found: dict) -> "Activities":
        head, background = Head.from_dict(found["head"]), frozenset(found["background"])
        if not background <= set(head.kinds):
            raise ValueError("The layer doesn't know what it is said to tell activities from")
        return cls(head, background, float(found["cutoff"]))


@dataclass(frozen=True)
class Taught:
    """What was taught and the version it is kept as."""

    activities: Activities
    version_id: str
    feature_version: int = FEATURES


def example(
    video: Path,
    clip: ClipLandmarks,
    part: tuple[float, float] | None,
    label: str,
    session: Hashable,
    background: bool,
    model: VideoModel,
) -> Example:
    """A reviewed clip, or the `part` of it that shows what it is of, as it is learned from: what
    the video model answered each time it was shown the next picture, as monitoring shows it and
    asks it."""
    _, answers = watch(video, clip, model, part)
    return Example(label, session, squash(answers), background)


def library() -> dict[str, list[Example]]:
    """Clips of other activities by kind, a few moments of each, described as `example` does. They
    are from films: of other people, in other rooms, than whoever is taught from."""
    with np.load(LIBRARY) as kept:
        seen, of, kinds, films = (kept[name] for name in ("seen", "clip", "kind", "film"))
    found: dict[str, list[Example]] = {}
    for index, (kind, film) in enumerate(zip(kinds, films, strict=True)):
        clip = Example(OTHER, f"film {film}", seen[of == index].astype(float), True)
        found.setdefault(str(kind), []).append(clip)
    return found


def learn(examples: list[Example], cutoff: float = DEFAULT_CUTOFF) -> Activities:
    """The layer that tells these apart, each clip weighing as much as another."""
    # Imported here so that a device, which never trains, doesn't need scikit-learn.
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x, labels, weights = [], [], []
    for clip in examples:
        count = len(clip.features)
        chosen = np.unique(np.linspace(0, count - 1, min(MOMENTS, count)).round().astype(int))
        x.append(clip.features[chosen])
        labels += [clip.label] * len(chosen)
        weights += [1 / max(1, len(chosen))] * len(chosen)
    x = np.concatenate(x)
    scaler = StandardScaler().fit(x)
    found = LogisticRegression(alpha=ALPHA, max_iter=1000, class_weight="balanced").fit(
        scaler.transform(x), labels, sample_weight=weights
    )
    steep = found.coef_ / scaler.scale_
    bias = found.intercept_ - steep @ scaler.mean_
    if len(found.classes_) == 2:  # then it has one row, for the second of them
        steep, bias = np.vstack([0 * steep, steep]), np.array([0.0, *bias])
    kinds = tuple(str(kind) for kind in found.classes_)
    background = frozenset(clip.label for clip in examples if clip.background)
    return Activities(Head(kinds, steep, bias), background, cutoff)


def alike(examples: list[Example], others: dict[str, list[Example]]) -> dict[str, str]:
    """The kinds of the library that show something being taught, and what."""
    found = {}
    for kind, clips in others.items():
        rest = [clip for name, more in others.items() if name != kind for clip in more]
        model = learn(examples + rest, ALIKE_SURE)
        said = Counter(clip_label(model.predict(clip.features)) for clip in clips)
        taken = {name: count for name, count in said.items() if name in _actions(model)}
        if taken and max(taken.values()) >= ALIKE * len(clips):
            found[kind] = max(taken, key=taken.get)
    return found


def _actions(model: Activities) -> list[str]:
    return [name for name in model.head.kinds if name not in model.background]


def teach(
    examples: list[Example], others: dict[str, list[Example]] | None = None
) -> tuple[Taught, dict, dict]:
    """A new model, its report and whether it passed. Raises TrainingError if there is too little
    to learn from. `others` are the clips of other activities, by kind, to tell them from: the
    library, unless a measurement gives its own."""
    others = library() if others is None else others
    seen = [clip for clip in examples if len(clip.features)]
    same = alike(seen, others) if any(not clip.background for clip in seen) else {}
    rest = [clip for kind, clips in others.items() if kind not in same for clip in clips]
    model, found = train(examples + rest, learn)
    for kind, name in same.items():
        found.warnings.append(
            f"The film clips of {kind.replace('_', ' ')} look like {name}, so they were not"
            " counted among other activities"
        )
    now = datetime.now(UTC)
    version = f"activities-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    actions = _actions(model)
    (backgrounds, false_alarms), (films, taken) = _tested(found, actions)
    report = asdict(found) | {
        "version_id": version,
        "created_at": now.isoformat(timespec="seconds"),
        "selected_model": "video_layer",
        "selected_metrics": {
            "names": actions,
            "clips": {name: found.activity_clips[name] for name in actions},
            "recognised": {name: found.confusion[name][name] for name in actions},
            "backgrounds": backgrounds,
            "false_alarms": false_alarms,
            "other_activities": films,
            "other_activities_taken": taken,
            "tested_on": found.tested_on,
        },
    }
    return Taught(model, version), report, checks(found, actions)


def _tested(report: Report, actions: list[str]) -> tuple[tuple[int, int], tuple[int, int]]:
    """(clips, of those taken for an activity) of the home's own everyday movement, and of the
    library's other activities."""
    counted = []
    for names in (set(report.confusion) - {*actions, OTHER}, {OTHER} & set(report.confusion)):
        clips = sum(report.activity_clips[name] for name in names)
        taken = sum(report.confusion[name][said] for name in names for said in actions)
        counted.append((clips, taken))
    return counted[0], counted[1]


def checks(report: Report, actions: list[str]) -> dict:
    """Whether a model did well enough, on clips it wasn't taught with, to be used."""
    clips, hits = report.activity_clips, {name: report.confusion[name][name] for name in actions}
    missed = [name for name in actions if hits[name] < RECOGNISED * clips[name]]
    (backgrounds, false_alarms), (films, taken) = _tested(report, actions)
    found = [
        {
            "name": "recognised",
            "passed": not missed,
            "detail": "; ".join(f"{name}: {hits[name]} of {clips[name]} clips" for name in actions),
        },
        {
            "name": "everyday_movement",
            "passed": backgrounds >= MIN_CLIPS,
            "detail": f"Tested against {backgrounds} clips of it from this home;"
            f" {MIN_CLIPS} are needed",
        },
        {
            "name": "false_alarms",
            "passed": false_alarms <= MAX_FALSE_ALARMS * backgrounds
            and taken <= MAX_FALSE_ALARMS * films,
            "detail": f"{false_alarms} of {backgrounds} clips of everyday movement, and {taken} of"
            f" {films} film clips of other activities, were taken for an activity",
        },
        {
            "name": "another_day",
            "passed": report.tested_on == "new sessions",
            "detail": "Tested on sittings it hadn't seen"
            if report.tested_on == "new sessions"
            else "Only tested on sittings it had seen. Record each activity in a second one",
        },
    ]
    return {"passed": all(check["passed"] for check in found), "checks": found}


class Outdated(Exception):
    """A version from an older version of this program. The message says what to do."""


class ActivityModels(ModelRegistry):
    """The versions taught at home. Without one switched on, nothing taught is recognised."""

    baseline = NONE
    model_file = "model.json"

    def _write_model(self, model: Taught, path: Path) -> None:
        path.write_text(json.dumps(model.activities.to_dict()) + "\n")

    def _baseline_entries(self) -> list[dict]:
        return []

    def active(self) -> Activities | None:
        """The one switched on. Raises Outdated if it can't be used any more."""
        version = self.active_version()
        if version == self.baseline:
            return None
        if self._load_state()["versions"][version]["feature_version"] != FEATURES:
            raise Outdated("It was taught by an older version of this program. Train again")
        return Activities.from_dict(json.loads(self.model_path(version).read_text()))

    def forget_person(self, person_id: Hashable) -> list[str]:
        """Delete every version somebody's clips taught: a model keeps the numbers of them. If
        one was in use, the one before it is again."""
        gone = [v["version_id"] for v in self.list_versions() if person_id in v["participant_ids"]]
        for version in gone:
            self.delete_version(version)
        return gone
