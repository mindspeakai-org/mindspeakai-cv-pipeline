"""Reproducible posture model comparison, calibration, regression gating and version registry.

Compares rules, v1 random forest, improved v2 random forest, gradient boosting, lightweight
temporal classifier and hybrid rule+model combinations under grouped participant validation.
Exported runtime models use pure-numpy JSON forests (zero pickle risk) with versioned metadata,
evaluation reports, integrity gates and rollback support.
"""

from __future__ import annotations

import json
import shutil
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from .posture_model import PostureModel, Tree

BUILTIN_VERSION = "builtin-9a1"
BUILTIN_MODEL_PATH = Path(__file__).parent / "data" / "posture_model.json"
UNSURE_GRID = (0.35, 0.45, 0.55, 0.60, 0.65, 0.75, 0.85)
TEMPERATURES = (0.7, 0.85, 1.0, 1.25, 1.5, 2.0)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def expected_calibration_error(probs: np.ndarray, y_idx: np.ndarray, bins: int = 10) -> float:
    """Weighted absolute gap between predicted confidence and empirical accuracy."""
    if len(y_idx) == 0:
        return 0.0
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_idx).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / len(y_idx)) * abs(correct[mask].mean() - conf[mask].mean())
    return round(float(ece), 4)


def brier_score(probs: np.ndarray, y_idx: np.ndarray) -> float:
    if len(y_idx) == 0:
        return 0.0
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_idx)), y_idx] = 1.0
    return round(float(np.mean(np.sum((probs - onehot) ** 2, axis=1))), 4)


def calibrate_temperature(probs: np.ndarray, y_idx: np.ndarray) -> tuple[float, float]:
    """Select the temperature in TEMPERATURES minimising NLL (log-loss) on OOF probabilities."""
    if len(y_idx) == 0:
        return 1.0, 0.0
    clipped = np.clip(probs, 1e-6, 1.0)
    log_p = np.log(clipped)
    best_t, best_nll = 1.0, float("inf")
    for temp in TEMPERATURES:
        scaled = np.exp(log_p / temp)
        scaled = scaled / np.maximum(scaled.sum(axis=1, keepdims=True), 1e-12)
        nll = float(-np.mean(np.log(np.clip(scaled[np.arange(len(y_idx)), y_idx], 1e-6, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, temp
    return best_t, round(best_nll, 4)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0 or temperature == 1.0:
        return probs
    scaled = np.exp(np.log(np.clip(probs, 1e-6, 1.0)) / temperature)
    return scaled / np.maximum(scaled.sum(axis=1, keepdims=True), 1e-12)


def score_predictions(truth: list[str], preds: list[str | None]) -> dict:
    """Per-class F1, unknown-penalised macro F1, and conditional accuracy when answered."""
    classes = sorted(set(truth))
    per_class = {}
    for cls in classes:
        tp = sum(t == cls and p == cls for t, p in zip(truth, preds, strict=True))
        fp = sum(t != cls and p == cls for t, p in zip(truth, preds, strict=True))
        fn = sum(t == cls and p != cls for t, p in zip(truth, preds, strict=True))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "samples": sum(t == cls for t in truth),
        }
    known = [(t, p) for t, p in zip(truth, preds, strict=True) if p is not None]
    macro_f1 = float(np.mean([per_class[c]["f1"] for c in classes])) if classes else 0.0
    accuracy = sum(t == p for t, p in zip(truth, preds, strict=True)) / max(len(truth), 1)
    unknown = 1.0 - (len(known) / max(len(truth), 1))
    cond_acc = sum(t == p for t, p in known) / len(known) if known else 0.0
    return {
        "per_class": per_class,
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(accuracy, 4),
        "unknown": round(unknown, 4),
        "accuracy_when_known": round(cond_acc, 4),
        "samples": len(truth),
    }


def _grouped_splitter(groups: np.ndarray):
    unique = len(set(groups.tolist()))
    if unique < 2:
        raise ValueError("Need at least 2 distinct participant groups for grouped validation")
    if unique <= 15:
        return LeaveOneGroupOut()
    return GroupKFold(n_splits=min(8, unique))


def _oof_probs(make_clf, x: np.ndarray, y: np.ndarray, groups: np.ndarray, classes: list[str]):
    splitter = _grouped_splitter(groups)
    probs = np.zeros((len(y), len(classes)), dtype=float)
    for train_idx, test_idx in splitter.split(x, y, groups):
        clf = make_clf()
        clf.fit(x[train_idx], y[train_idx])
        pred_p = clf.predict_proba(x[test_idx])
        for col, cls_name in enumerate(clf.classes_):
            probs[test_idx, classes.index(cls_name)] = pred_p[:, col]
    return probs


def export_forest(
    clf,
    unsure: float,
    feature_version: int = 2,
    temperature: float = 1.0,
    version_id: str = "custom",
) -> PostureModel:
    return PostureModel(
        tuple(str(c) for c in clf.classes_),
        tuple(Tree.grown(estimator.tree_) for estimator in clf.estimators_),
        float(unsure),
        feature_version=feature_version,
        temperature=float(temperature),
        version_id=version_id,
    )


def compare_and_train(
    x_v1: np.ndarray,
    x_v2: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    rule_preds: list[str | None],
    scenarios: list[str] | None = None,
    reliability_margin: float = 0.02,
    seed: int = 0,
) -> tuple[PostureModel, dict]:
    """Compare rules, RF v1, RF v2, ExtraTrees v2, HistGB v2 and hybrids under grouped CV.

    Returns the best deployable JSON PostureModel (pure-numpy forest) and the full comparison
    report including calibration, per-scenario breakdown and conditional vs end-to-end scores.
    """
    classes = sorted(set(y.tolist()))
    if len(classes) < 2:
        raise ValueError("Need at least 2 posture classes to train")
    y_idx = np.array([classes.index(label) for label in y], dtype=int)
    truth_list = y.tolist()
    ruled = [r if r in classes else None for r in rule_preds]
    rule_score = score_predictions(truth_list, ruled)
    acc_floor = max(0.0, rule_score["accuracy_when_known"] - reliability_margin)

    candidates = {
        "rf_v1": (
            x_v1,
            1,
            lambda: RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=seed,
                n_jobs=4,
            ),
            True,
        ),
        "rf_v2": (
            x_v2,
            2,
            lambda: RandomForestClassifier(
                n_estimators=160,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=4,
            ),
            True,
        ),
        "extratrees_v2": (
            x_v2,
            2,
            lambda: ExtraTreesClassifier(
                n_estimators=160,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed,
                n_jobs=4,
            ),
            True,
        ),
        "hgb_v2": (
            x_v2,
            2,
            lambda: HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=6,
                class_weight="balanced",
                random_state=seed,
            ),
            False,  # evaluated in report; runtime deployment uses pure-numpy JSON forest
        ),
    }

    report_models = {}
    deployable_choice = None
    for name, (x_mat, fver, make_clf, deployable) in candidates.items():
        oof_raw = _oof_probs(make_clf, x_mat, y, groups, classes)
        temp, nll = calibrate_temperature(oof_raw, y_idx)
        oof_cal = apply_temperature(oof_raw, temp)
        ece_raw = expected_calibration_error(oof_raw, y_idx)
        ece_cal = expected_calibration_error(oof_cal, y_idx)
        brier_cal = brier_score(oof_cal, y_idx)

        alone_sweep, hybrid_sweep = {}, {}
        for unsure in UNSURE_GRID:
            top_idx = oof_cal.argmax(axis=1)
            preds_alone = [
                classes[i] if p[i] >= unsure else None
                for p, i in zip(oof_cal, top_idx, strict=True)
            ]
            alone_sweep[str(unsure)] = score_predictions(truth_list, preds_alone)
            preds_hybrid = [
                r if r is not None else s for r, s in zip(ruled, preds_alone, strict=True)
            ]
            hybrid_sweep[str(unsure)] = score_predictions(truth_list, preds_hybrid)

        reliable_u = [
            u for u in hybrid_sweep if hybrid_sweep[u]["accuracy_when_known"] >= acc_floor
        ]
        chosen_u = max(
            reliable_u or [str(UNSURE_GRID[-1])],
            key=lambda u: hybrid_sweep[u]["macro_f1"],
        )
        chosen_hybrid = hybrid_sweep[chosen_u]
        chosen_alone = alone_sweep[chosen_u]

        # Conditional classification accuracy (given a pose was read, always answering)
        top_idx = oof_cal.argmax(axis=1)
        always_preds = [classes[i] for i in top_idx]
        cond_only = score_predictions(truth_list, always_preds)

        entry = {
            "feature_version": fver,
            "deployable_json": deployable,
            "temperature": temp,
            "nll_calibrated": nll,
            "ece_before": ece_raw,
            "ece_after": ece_cal,
            "brier_after": brier_cal,
            "chosen_unsure": float(chosen_u),
            "as_reliable_as_rules": bool(reliable_u),
            "conditional_accuracy": cond_only["accuracy"],
            "conditional_macro_f1": cond_only["macro_f1"],
            "alone": chosen_alone,
            "hybrid": chosen_hybrid,
        }
        if scenarios is not None and len(scenarios) == len(truth_list):
            preds_hybrid_chosen = [
                r if r is not None else (classes[i] if p[i] >= float(chosen_u) else None)
                for r, p, i in zip(ruled, oof_cal, top_idx, strict=True)
            ]
            by_sc: dict[str, dict] = {}
            for sc_name in sorted(set(scenarios)):
                idxs = [i for i, s in enumerate(scenarios) if s == sc_name]
                sc_t = [truth_list[i] for i in idxs]
                sc_p = [preds_hybrid_chosen[i] for i in idxs]
                by_sc[sc_name] = score_predictions(sc_t, sc_p)
            entry["by_scenario"] = by_sc
        report_models[name] = entry

        if deployable:
            key = (
                1 if entry["as_reliable_as_rules"] else 0,
                entry["hybrid"]["macro_f1"],
                entry["hybrid"]["accuracy_when_known"],
            )
            if deployable_choice is None or key > deployable_choice[0]:
                deployable_choice = (key, name, x_mat, fver, make_clf, float(chosen_u), temp)

    assert deployable_choice is not None
    _, best_name, best_x, best_fver, best_make, best_u, best_t = deployable_choice
    version_id = f"posture-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    fitted = best_make().fit(best_x, y)
    model = export_forest(fitted, best_u, best_fver, best_t, version_id=version_id)

    report = {
        "version_id": version_id,
        "created_at": _now(),
        "samples": len(y),
        "classes": dict(Counter(truth_list)),
        "groups": dict(Counter(groups.tolist())),
        "group_count": len(set(groups.tolist())),
        "rules": rule_score,
        "models": report_models,
        "selected_model": best_name,
        "selected_feature_version": best_fver,
        "selected_unsure": best_u,
        "selected_temperature": best_t,
        "selected_metrics": report_models[best_name]["hybrid"],
        "selected_conditional": {
            "accuracy": report_models[best_name]["conditional_accuracy"],
            "macro_f1": report_models[best_name]["conditional_macro_f1"],
        },
        "note": (
            "Grouped out-of-fold validation by participant. Conditional accuracy assumes "
            "every read pose is answered; hybrid metrics count unknown as wrong."
        ),
    }
    return model, report


def evaluate_promotion_gates(
    report: dict,
    active_metrics: dict | None = None,
    leakage_ok: bool = True,
    max_regression: float = 0.01,
    min_accuracy_when_known: float = 0.70,
    max_unknown: float = 0.45,
) -> dict:
    """Decide whether a newly trained model passes integrity and non-regression gates."""
    checks = []
    sel = report["selected_metrics"]
    checks.append(
        {
            "name": "leakage_check",
            "passed": bool(leakage_ok),
            "detail": "Dataset passed leakage & consent checks"
            if leakage_ok
            else "Leakage/consent errors present",
        }
    )
    checks.append(
        {
            "name": "min_groups",
            "passed": int(report.get("group_count", 0)) >= 2,
            "detail": f"{report.get('group_count', 0)} participant group(s) used in CV",
        }
    )
    checks.append(
        {
            "name": "min_classes",
            "passed": len(report.get("classes", {})) >= 2,
            "detail": f"{len(report.get('classes', {}))} posture classes present",
        }
    )
    checks.append(
        {
            "name": "accuracy_when_known",
            "passed": sel["accuracy_when_known"] >= min_accuracy_when_known,
            "detail": (f"{sel['accuracy_when_known']:.3f} (floor {min_accuracy_when_known:.2f})"),
        }
    )
    checks.append(
        {
            "name": "unknown_rate",
            "passed": sel["unknown"] <= max_unknown,
            "detail": f"{sel['unknown']:.3f} (ceiling {max_unknown:.2f})",
        }
    )
    if active_metrics and active_metrics.get("macro_f1") is not None:
        base_f1 = float(active_metrics["macro_f1"])
        passed_reg = sel["macro_f1"] >= base_f1 - max_regression
        checks.append(
            {
                "name": "non_regression_macro_f1",
                "passed": passed_reg,
                "detail": (
                    f"{sel['macro_f1']:.3f} vs active {base_f1:.3f} "
                    f"(allowed drop {max_regression:.2f})"
                ),
            }
        )
    else:
        checks.append(
            {
                "name": "non_regression_macro_f1",
                "passed": True,
                "detail": "No prior active macro F1 recorded for comparison",
            }
        )
    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


class ModelRegistry:
    """Versioned local registry with activation, rollback and impact tracking: for posture models
    here, and for activities taught at home in `custom`."""

    baseline = BUILTIN_VERSION  # what is used while no version of one's own is
    model_file = "model.json"

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "registry.json"

    def _write_model(self, model: PostureModel, path: Path) -> None:
        path.write_text(json.dumps(model.to_dict()) + "\n")

    def _baseline_entries(self) -> list[dict]:
        """How the baseline is listed among the versions, if it is a model."""
        return [
            {
                "version_id": BUILTIN_VERSION,
                "builtin": True,
                "created_at": "2026-12-22T00:14:00+00:00",
                "feature_version": 1,
                "selected_model": "rf_v1_phase9a1",
                "metrics": None,
                "gates": {"passed": True, "checks": []},
                "training_recording_ids": [],
                "participant_ids": [],
                "affected_by_deletion": False,
                "note": "Shipped Phase 9A.1 baseline random forest (rules fallback).",
            }
        ]

    def _load_state(self) -> dict:
        if not self.state_path.exists():
            return {"active_version": self.baseline, "history": [self.baseline], "versions": {}}
        return json.loads(self.state_path.read_text())

    def _save_state(self, state: dict) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(self.state_path)

    def active_version(self) -> str:
        return self._load_state().get("active_version", self.baseline)

    def model_path(self, version_id: str) -> Path:
        return self.root / version_id / self.model_file

    def active_model_path(self) -> Path:
        path = self.model_path(self.active_version())
        return path if path.exists() else BUILTIN_MODEL_PATH

    def list_versions(self) -> list[dict]:
        state = self._load_state()
        active = state.get("active_version", self.baseline)
        items = [
            {**entry, "active": active == entry["version_id"]} for entry in self._baseline_entries()
        ]
        for vid, meta in sorted(
            state.get("versions", {}).items(),
            key=lambda pair: pair[1].get("created_at", ""),
            reverse=True,
        ):
            items.append({**meta, "version_id": vid, "active": active == vid, "builtin": False})
        return items

    def register(
        self,
        model: PostureModel,
        report: dict,
        gates: dict,
        training_recording_ids: list[str],
        participant_ids: list[str],
        dataset_version: int = 1,
        auto_activate: bool = True,
    ) -> dict:
        vid = model.version_id
        folder = self.root / vid
        folder.mkdir(parents=True, exist_ok=True)
        self._write_model(model, self.model_path(vid))
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")

        meta = {
            "version_id": vid,
            "created_at": report["created_at"],
            "feature_version": model.feature_version,
            "selected_model": report["selected_model"],
            "dataset_version": dataset_version,
            "metrics": report["selected_metrics"],
            "conditional": report.get("selected_conditional"),
            "gates": gates,
            "training_recording_ids": sorted(set(training_recording_ids)),
            "participant_ids": sorted(set(participant_ids)),
            "affected_by_deletion": False,
            "deletion_notes": [],
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

        state = self._load_state()
        state.setdefault("versions", {})[vid] = meta
        activated = False
        if auto_activate and gates.get("passed"):
            state["active_version"] = vid
            state.setdefault("history", [self.baseline]).append(vid)
            activated = True
        self._save_state(state)
        return {**meta, "active": activated, "builtin": False}

    def get_report(self, version_id: str) -> dict | None:
        if version_id == BUILTIN_VERSION:
            return {
                "version_id": BUILTIN_VERSION,
                "builtin": True,
                "note": "Phase 9A.1 shipped baseline. See PHASE_9A_1.md for development metrics.",
            }
        path = self.root / version_id / "report.json"
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def activate(self, version_id: str, force: bool = False) -> dict:
        state = self._load_state()
        if version_id != self.baseline:
            meta = state.get("versions", {}).get(version_id)
            if meta is None or not self.model_path(version_id).exists():
                raise FileNotFoundError(f"Unknown model version '{version_id}'")
            if not meta.get("gates", {}).get("passed") and not force:
                raise ValueError(
                    "Model did not pass regression/integrity gates. Pass force=true to override."
                )
            if meta.get("affected_by_deletion") and not force:
                raise ValueError(
                    "Model learned from deleted data. Retrain from remaining data first."
                )
        state["active_version"] = version_id
        history = state.setdefault("history", [self.baseline])
        if not history or history[-1] != version_id:
            history.append(version_id)
        self._save_state(state)
        return {"active_version": version_id}

    def rollback(self) -> dict:
        state = self._load_state()
        history = state.get("history", [self.baseline])
        current = state.get("active_version", self.baseline)
        while history and history[-1] == current:
            history.pop()
        versions = state.get("versions", {})
        # Never back to a model that is gone, or that learned from data deleted since
        while history and history[-1] != self.baseline:
            affected = versions.get(history[-1], {}).get("affected_by_deletion")
            if self.model_path(history[-1]).exists() and not affected:
                break
            history.pop()
        target = history[-1] if history else self.baseline
        state["active_version"] = target
        state["history"] = history or [self.baseline]
        self._save_state(state)
        return {"previous_version": current, "active_version": target}

    def record_deletion(
        self, recording_id: str | None = None, participant_id: str | None = None
    ) -> list[dict]:
        """Flag any trained models that included the deleted recording or participant."""
        state = self._load_state()
        affected = []
        changed = False
        for vid, meta in state.get("versions", {}).items():
            hits = []
            if recording_id and recording_id in set(meta.get("training_recording_ids") or []):
                hits.append(f"recording {recording_id}")
            if participant_id and participant_id in set(meta.get("participant_ids") or []):
                hits.append("a participant")
            if hits:
                meta["affected_by_deletion"] = True
                if participant_id in (meta.get("participant_ids") or []):
                    self._forget_name(vid, meta, participant_id)
                note = f"{_now()}: deleted {'a participant' if participant_id else hits[0]}"
                meta.setdefault("deletion_notes", []).append(note)
                affected.append(
                    {
                        "version_id": vid,
                        "active": state.get("active_version") == vid,
                        "reasons": hits,
                        "note": (
                            "Model weights cannot selectively unlearn deleted data. "
                            "Roll back or retrain from the remaining dataset."
                        ),
                    }
                )
                changed = True
        if changed:
            self._save_state(state)
        return affected

    def _forget_name(self, version_id: str, meta: dict, name: str) -> None:
        """The model's records name who it learned from. Someone deleted is named no longer."""
        gone = f"deleted-{uuid.uuid4().hex[:6]}"
        meta["participant_ids"] = [gone if p == name else p for p in meta["participant_ids"]]
        folder = self.root / version_id
        report_path = folder / "report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            report["groups"] = {
                gone if group == name else group: count
                for group, count in (report.get("groups") or {}).items()
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    def delete_version(self, version_id: str) -> bool:
        if version_id == self.baseline:
            raise ValueError("Cannot delete the built-in baseline model")
        state = self._load_state()
        if version_id not in state.get("versions", {}):
            return False
        if state.get("active_version") == version_id:
            self.rollback()
            state = self._load_state()
        # The files first: if it is cut short, it is still listed, to try again
        folder = self.root / version_id
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            # A previous attempt may have removed the folder before saving the registry.
            if folder.exists():
                raise
        state["versions"].pop(version_id, None)
        history = [v for v in state.get("history", []) if v != version_id]
        state["history"] = history or [self.baseline]
        self._save_state(state)
        return True
