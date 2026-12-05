"""Profile, run bounded development trials, validate once, then export."""

from __future__ import annotations

import json
import os
import tempfile
import time
from hashlib import sha256
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Callable

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier

from src.agents import Agents
from src.data import build_validation, fingerprints, profile, read_csv, sample_positions, training_inputs
from src.evaluation import deployment_decision, error_analysis, score
from src.models import candidates, fit_candidate, reference_tree
from src.predict import FORMAT_VERSION, predict_file
from src.reporting import model_report
from src.trials import run_trial


@dataclass(frozen=True)
class TaskSpec:
    train: Path
    target: str
    out: Path
    id_column: str | None = None
    predict: Path | None = None
    split: str = "identical"
    group_column: str | None = None
    holdout_size: float = 0.20
    cv_folds: int = 3
    max_trials: int = 3
    search_seconds: float = 180.0
    threads: int = 2
    seed: int = 42
    retail_features: bool = False
    exclude_columns: tuple[str, ...] = ()
    agent_model: str | None = None
    agent_review_model: str | None = None
    max_train_rows: int | None = None
    target_macro_f1: float | None = None
    time_column: str | None = None
    openrouter: bool = False

    def validate(self) -> None:
        if self.split not in {"identical", "stratified", "temporal"}:
            raise ValueError("Choose identical, stratified, or temporal validation.")
        if self.group_column and self.split != "identical":
            raise ValueError("--group-column requires grouped validation, the default split.")
        if bool(self.time_column) != (self.split == "temporal"):
            raise ValueError("--time-column and --split temporal must be used together.")
        roles = [column for column in (self.target, self.id_column, self.group_column, self.time_column) if column]
        if len(roles) != len(set(roles)):
            raise ValueError("Target, ID, group, and time roles require distinct columns.")
        if not 0 < self.holdout_size < 1:
            raise ValueError("Holdout size must be between 0 and 1.")
        if min(self.cv_folds - 1, self.max_trials, self.threads) < 1:
            raise ValueError("Use at least two CV folds, one trial, and one CPU thread.")
        if not np.isfinite(self.search_seconds) or self.search_seconds <= 0:
            raise ValueError("Search time must be a positive number.")
        if not 0 <= self.seed < 2**32 - 3:
            raise ValueError("Seed must be an unsigned integer below 4294967293.")
        if self.max_train_rows is not None and self.max_train_rows < 1:
            raise ValueError("Maximum training rows must be positive.")
        if self.target_macro_f1 is not None and not 0 < self.target_macro_f1 <= 1:
            raise ValueError("Target macro-F1 must be greater than zero and at most one.")
        if self.out.exists():
            raise ValueError(f"Output directory already exists: {self.out}. Choose a new run directory.")


def write_json(path: Path, result: dict) -> None:
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def rank(trial: dict) -> tuple[float, float, float]:
    cv = trial["mean_cv"]
    return cv["macro_f1"], cv["balanced_accuracy"], -trial["seconds"]


def summarize_trial(trial: dict, class_counts: dict) -> dict:
    summary = {"model": trial["model"], "status": trial["status"], "seconds": trial["seconds"]}
    if trial["status"] == "complete":
        total = sum(class_counts.values())
        rare = [name for name, count in class_counts.items() if count / total < .01]
        summary.update(**trial["mean_cv"], macro_f1_std=trial["macro_f1_std"])
        summary["rare_class_recall"] = [
            {"development_support": class_counts[name], **trial["class_cv"][name]} for name in sorted(
                rare, key=lambda label: class_counts[label]
            )[:10]
        ]
    return summary


def search(
    spec: TaskSpec, development, labels, folds, dev_profile: dict,
    progress: Callable[[str], None],
) -> tuple[list[dict], Agents, str, dict]:
    available = candidates(labels, dev_profile)
    settings = {"retail": spec.retail_features, "seed": spec.seed, "threads": spec.threads}
    descriptions = {name: candidate.describe(spec.seed, spec.threads) for name, candidate in available.items()}
    agents = Agents(spec.agent_model, spec.agent_review_model, openrouter=spec.openrouter)
    deadline = time.perf_counter() + spec.search_seconds
    trials = []
    remaining = dict(descriptions)

    def has_time() -> bool:
        return time.perf_counter() < deadline

    def target_met() -> bool:
        return spec.target_macro_f1 is not None and any(
            trial["mean_cv"]["macro_f1"] >= spec.target_macro_f1
            for trial in trials if trial["status"] == "complete"
        )

    def summaries() -> list[dict]:
        return [summarize_trial(trial, dev_profile["class_counts"]) for trial in trials]

    with tempfile.TemporaryDirectory(prefix="automl-trial-") as directory:
        folder = Path(directory)

        def attempt(name: str) -> None:
            configuration = remaining.pop(name)
            budget_now = time.perf_counter()
            slots = min(spec.max_trials - len(trials), len(remaining) + 1)
            allocated = max(0.0, deadline - budget_now) / slots
            progress(f"Entwicklungsvalidierung für {name}")
            result = run_trial(folder, {
                "features": development, "labels": labels, "folds": folds,
                "candidate": available[name], "settings": settings,
            }, min(deadline, budget_now + allocated))
            trials.append({
                "model": name, "configuration": {**asdict(available[name]), **configuration},
                "parameters": configuration["parameters"], "budget_seconds": round(allocated, 3), **result,
            })

        attempt("random_forest")
        planned = max(0, spec.max_trials - 1 - int(spec.max_trials >= 3))
        if planned and remaining and has_time() and not target_met():
            plan = agents.plan(
                dev_profile, remaining, limit=planned, incumbent=summaries()[0],
                seconds_left=deadline - time.perf_counter(),
            )
            for name in plan:
                if not has_time() or target_met():
                    break
                attempt(name)

        if len(trials) < spec.max_trials and remaining and has_time() and not target_met():
            completed = [trial for trial in trials if trial["status"] == "complete"]
            rule_choice = None
            if not completed:
                rule_choice = "logistic_regression" if "logistic_regression" in remaining else next(iter(remaining))
            else:
                best = max(completed, key=rank)
                rare_metrics = summarize_trial(best, dev_profile["class_counts"])["rare_class_recall"]
                weighted = best["model"] + "_weighted"
                if weighted in remaining and any(item["mean_recall"] < .75 for item in rare_metrics):
                    rule_choice = weighted
            choice = agents.review(
                summaries(), remaining, deadline - time.perf_counter(), rule_choice=rule_choice,
            )
            if choice and has_time():
                attempt(choice)

    if target_met():
        reason = "development_target_reached"
    elif not has_time():
        reason = "search_time_limit"
    elif len(trials) >= spec.max_trials:
        reason = "trial_limit"
    else:
        reason = "review_completed"
    return trials, agents, reason, available


def run(spec: TaskSpec, progress: Callable[[str], None] = print) -> dict:
    start = time.perf_counter()
    spec.validate()
    progress("CSV lesen und Validierung vorbereiten")
    text_columns = tuple(column for column in (spec.target, spec.id_column, spec.group_column, spec.time_column) if column)
    frame = read_csv(spec.train, text_columns)
    features, labels = training_inputs(frame, spec.target, spec.id_column, spec.group_column)
    missing_exclusions = set(spec.exclude_columns).difference(features.columns)
    if missing_exclusions:
        raise ValueError(f"Unknown excluded feature columns: {', '.join(sorted(missing_exclusions))}.")
    features = features.drop(columns=list(spec.exclude_columns))
    if not len(features.columns):
        raise ValueError("Keep at least one feature column.")
    for role, name in (("validation group", spec.group_column), ("time", spec.time_column)):
        if name and name not in frame:
            raise ValueError(f"Missing {role} column: {name}.")

    hashes = fingerprints(features)
    if spec.group_column:
        groups = frame[spec.group_column]
    else:
        groups = hashes if spec.split == "identical" else None
    times = frame[spec.time_column] if spec.time_column else None
    validation = build_validation(labels, groups, spec.holdout_size, spec.cv_folds, spec.seed, times=times)
    development = features.iloc[validation.development]
    dev_labels = labels.iloc[validation.development]
    dev_groups = groups.iloc[validation.development] if groups is not None else None
    dev_profile = profile(
        development, dev_labels, groups=dev_groups, group_column=spec.group_column, time_column=spec.time_column,
    )

    # Sample the fit side after splitting. Every candidate sees identical training and validation rows.
    folds = [
        (fit[sample_positions(dev_labels.iloc[fit], spec.max_train_rows, spec.seed + index)], val)
        for index, (fit, val) in enumerate(validation.folds, start=1)
    ]
    dev_positions = sample_positions(dev_labels, spec.max_train_rows, spec.seed)
    final_positions = sample_positions(labels, spec.max_train_rows, spec.seed)
    dev_profile["validation"] = {
        "strategy": "group_column" if spec.group_column else spec.split,
        "folds": len(folds),
        "smallest_validation_class": min(int(dev_labels.iloc[val].value_counts().min()) for _, val in folds),
        "min_training_rows_per_fold": min(len(fit) for fit, _ in folds),
        "max_training_rows_per_fold": max(len(fit) for fit, _ in folds),
    }

    trials, agents, stop_reason, available = search(spec, development, dev_labels, folds, dev_profile, progress)
    completed = [trial for trial in trials if trial["status"] == "complete"]
    if not completed:
        reasons = "; ".join(f"{trial['model']}: {trial.get('error', trial['status'])}" for trial in trials)
        raise ValueError(f"No candidate completed cross-validation. {reasons}")

    winner = max(completed, key=rank)["model"]
    settings = {"retail": spec.retail_features, "seed": spec.seed, "threads": spec.threads}
    progress(f"{winner} und beide Baselines auf dem reservierten Holdout bewerten")
    holdout = features.iloc[validation.holdout]
    holdout_labels = labels.iloc[validation.holdout]
    development_fit, dev_labels_fit = development.iloc[dev_positions], dev_labels.iloc[dev_positions]
    selected = fit_candidate(available[winner], development_fit, dev_labels_fit, **settings)
    dummy = DummyClassifier(strategy="most_frequent").fit(development_fit, dev_labels_fit)
    winner_predictions = selected.predict(holdout)
    holdout_scores = {
        winner: score(holdout_labels, winner_predictions),
        "dummy": score(holdout_labels, dummy.predict(holdout)),
        "decision_tree": score(
            holdout_labels,
            reference_tree(development_fit, dev_labels_fit, holdout, retail=spec.retail_features),
        ),
    }
    winner_f1 = holdout_scores[winner]["metrics"]["macro_f1"]
    beats_both = all(winner_f1 > holdout_scores[name]["metrics"]["macro_f1"] for name in ("dummy", "decision_tree"))
    shared_features = int(hashes.iloc[validation.holdout].isin(hashes.iloc[validation.development]).sum())
    audit = {
        "target_in_features": spec.target in features,
        "row_id_in_features": spec.id_column in features,
        "holdout_row_overlap": int(np.intersect1d(validation.development, validation.holdout).size),
        "cv_row_overlaps": [int(np.intersect1d(fit, val).size) for fit, val in folds],
        "holdout_feature_twins": shared_features,
        "holdout_group_overlap": (
            int(groups.iloc[validation.holdout].isin(groups.iloc[validation.development]).sum())
            if groups is not None else None
        ),
    }
    decision = deployment_decision(winner_f1, beats_both, spec.target_macro_f1)
    report = {
        "selected_model": winner,
        "selection_metric": "macro_f1",
        "beats_both_baselines": beats_both,
        "stop_reason": stop_reason,
        "target_macro_f1": spec.target_macro_f1,
        "validation": {
            "split": spec.split, "group_column": spec.group_column, "time_column": spec.time_column,
            "seed": spec.seed, "development_rows": len(development), "holdout_rows": len(holdout),
            "holdout_rows_with_development_feature_twin": shared_features,
            "holdout_index_hash": sha256(np.sort(validation.holdout).astype("<i8").tobytes()).hexdigest(),
            "cv_folds": len(folds), "training_rows_per_fold": [len(fit) for fit, _ in folds],
            "validation_rows_per_fold": [len(val) for _, val in folds],
            "holdout_fit_rows": len(dev_positions), "deployment_fit_rows": len(final_positions),
            "max_train_rows": spec.max_train_rows,
        },
        "holdout": holdout_scores,
        "error_analysis": error_analysis(holdout_labels, winner_predictions),
        "validation_audit": audit,
        "decision": decision,
        "candidate_catalog": {name: candidate.describe(spec.seed, spec.threads) for name, candidate in available.items()},
        "trials": trials,
        "agents": {"events": agents.events, "usage": agents.usage},
    }

    progress(f"{winner} für den Export auf {len(final_positions):,} gelabelten Zeilen trainieren")
    full_model = fit_candidate(available[winner], features.iloc[final_positions], labels.iloc[final_positions], **settings)
    bundle = {
        "format_version": FORMAT_VERSION, "classifier": full_model,
        "target": spec.target, "id_column": spec.id_column,
        "feature_columns": list(features.columns), "classes": sorted(labels.unique()),
    }
    spec.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=spec.out.parent, prefix=".automl-") as root:
        staged = Path(root) / "output"
        staged.mkdir()
        joblib.dump(bundle, staged / "model.joblib", compress=3)
        write_json(staged / "task_spec.json", {
            **asdict(spec), "train": str(spec.train), "out": str(spec.out),
            "predict": str(spec.predict) if spec.predict else None,
        })
        write_json(staged / "profile.json", dev_profile)
        with (staged / "experiments.jsonl").open("w", encoding="utf-8") as log:
            for trial in trials:
                log.write(json.dumps(trial, ensure_ascii=False, allow_nan=False) + "\n")
        if spec.predict:
            progress("submission.csv mit dem exportierten Modell erzeugen")
            report["submission_rows"] = predict_file(staged / "model.joblib", spec.predict, staged / "submission.csv")
        report["elapsed_seconds"] = round(time.perf_counter() - start, 3)
        write_json(staged / "report.json", report)
        write_json(staged / "decision.json", decision)
        write_json(staged / "leakage_audit.json", audit)
        (staged / "model_report.md").write_text(model_report(report), encoding="utf-8")
        os.rename(staged, spec.out)
    return report
