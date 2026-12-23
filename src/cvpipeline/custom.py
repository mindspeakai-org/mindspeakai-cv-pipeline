"""Activities taught at home, for the Monitor page to recognise by how somebody moves.

Whoever lives there records an activity a few times, and everyday movement to tell it from. The
clips, their review and the classifier are the Train page's own (`activity`, `classifier`). Only
what they are described with differs: `examples` measures a clip as monitoring would have measured
the same movement at the time (`movement.rows`), so what is learned here can be recognised there.

`teach` measures a model on clips it wasn't taught with, and `checks` says whether that was good
enough. Every model is kept as a version by `ActivityModels`, and none is used until somebody
switches it on; one that didn't do well enough takes a second, deliberate, yes. `interactions`
then tells what it says, once most of several looks agree.

It says what is done, never by whom: it isn't told who is in a clip, and no face is involved.
"""

import uuid
from collections.abc import Hashable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .activity import MAX_FALSE_ALARMS, Report, train
from .classifier import MIN_CLIPS, Classifier, Example
from .landmarks import ClipLandmarks
from .movement import LONGEST_LEARNED, rows
from .posture_train import ModelRegistry

NONE = "none"  # nothing taught is used
FEATURES = 1  # raise when `movement.LEARNED` changes, so that older models are taught again
RECOGNISED = 0.6  # the share of an activity's clips that must be, for each of them


@dataclass(frozen=True)
class Taught:
    """A classifier and the version it is kept as."""

    classifier: Classifier
    version_id: str
    feature_version: int = FEATURES


def example(clip: ClipLandmarks, label: str, session: Hashable, background: bool) -> Example:
    """A reviewed clip as it is learned from. Monitoring says nothing before it has seen as much
    as a model looks at, so a clip longer than that is described from there on."""
    first = min(LONGEST_LEARNED, max(1.0, clip.duration - 0.5))
    return Example(label, session, rows(clip, first=first), background)


def teach(examples: list[Example]) -> tuple[Taught, dict, dict]:
    """A new model, its report and whether it passed. Raises TrainingError if there is too little
    to learn from."""
    classifier, found = train(examples)
    now = datetime.now(UTC)
    version = f"activities-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    actions = [name for name in found.labels if name not in classifier.background]
    report = asdict(found) | {
        "version_id": version,
        "created_at": now.isoformat(timespec="seconds"),
        "selected_model": "extra_trees",
        "selected_metrics": {
            "names": actions,
            "clips": {name: found.activity_clips[name] for name in actions},
            "recognised": {name: found.confusion[name][name] for name in actions},
            "backgrounds": found.backgrounds,
            "false_alarms": found.false_alarms,
            "tested_on": found.tested_on,
        },
    }
    return Taught(classifier, version), report, checks(found, actions)


def checks(report: Report, actions: list[str]) -> dict:
    """Whether a model did well enough, on clips it wasn't taught with, to be used."""
    clips, hits = report.activity_clips, {name: report.confusion[name][name] for name in actions}
    missed = [name for name in actions if hits[name] < RECOGNISED * clips[name]]
    found = [
        {
            "name": "recognised",
            "passed": not missed,
            "detail": "; ".join(f"{name}: {hits[name]} of {clips[name]} clips" for name in actions),
        },
        {
            "name": "everyday_movement",
            "passed": report.backgrounds >= MIN_CLIPS,
            "detail": f"Tested against {report.backgrounds} clips of it; {MIN_CLIPS} are needed",
        },
        {
            "name": "false_alarms",
            "passed": report.false_alarms <= MAX_FALSE_ALARMS * report.backgrounds,
            "detail": f"{report.false_alarms} of {report.backgrounds} clips of everyday movement"
            " were taken for an activity",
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
    model_file = "model.joblib"

    def _write_model(self, model: Taught, path: Path) -> None:
        model.classifier.save(path)

    def _baseline_entries(self) -> list[dict]:
        return []

    def active(self) -> Classifier | None:
        """The one switched on. Raises Outdated if it can't be used any more."""
        version = self.active_version()
        if version == self.baseline:
            return None
        meta = self._load_state()["versions"][version]
        path = self.model_path(version)
        found = Classifier.load(path) if meta["feature_version"] == FEATURES else None
        if found is None:
            raise Outdated("It was taught by an older version of this program. Train again")
        return found

    def forget_person(self, person_id: Hashable) -> list[str]:
        """Delete every version somebody's clips taught: a model keeps the numbers of them. If
        one was in use, the one before it is again."""
        gone = [v["version_id"] for v in self.list_versions() if person_id in v["participant_ids"]]
        for version in gone:
            self.delete_version(version)
        return gone
