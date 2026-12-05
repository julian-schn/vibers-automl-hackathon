"""Run one comparable cross-validation trial in an interruptible process."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import joblib

from src.evaluation import score
from src.models import fit_candidate


def evaluate(request: dict) -> dict:
    features, labels = request["features"], request["labels"]
    folds = []
    per_fold = []
    for fit, validation in request["folds"]:
        model = fit_candidate(
            request["candidate"], features.iloc[fit], labels.iloc[fit], **request["settings"],
        )
        result = score(labels.iloc[validation], model.predict(features.iloc[validation]))
        folds.append(result["metrics"])
        per_fold.append(result["per_class"])
    class_metrics = {}
    for label in sorted(labels.unique()):
        seen = [fold[label] for fold in per_fold if label in fold]
        class_metrics[label] = {
            "mean_recall": round(mean(fold["recall"] for fold in seen), 6),
            "mean_f1": round(mean(fold["f1"] for fold in seen), 6),
            "validation_rows": sum(fold["support"] for fold in seen),
        }
    return {
        "status": "complete",
        "fold_metrics": folds,
        "mean_cv": {
            metric: round(mean(result[metric] for result in folds), 6)
            for metric in ("macro_f1", "balanced_accuracy", "weighted_f1")
        },
        "macro_f1_std": round(pstdev(result["macro_f1"] for result in folds), 6),
        "class_cv": class_metrics,
    }


def run_trial(folder: Path, request: dict, deadline: float) -> dict:
    start = time.perf_counter()
    source, result = folder / "trial_request.joblib", folder / "trial_result.joblib"
    if result.exists():
        result.unlink()
    joblib.dump(request, source)
    seconds_left = deadline - time.perf_counter()
    if seconds_left <= 0:
        return {"status": "timeout", "seconds": round(time.perf_counter() - start, 3)}

    threads = str(request["settings"]["threads"])
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "VECLIB_MAXIMUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
    }
    try:
        process = subprocess.run(
            [sys.executable, "-B", "-m", "src.trials", str(source), str(result)],
            env=environment, timeout=seconds_left, capture_output=True, text=True,
        )
    except subprocess.TimeoutExpired:
        outcome = {"status": "timeout"}
    else:
        if process.returncode == 0 and result.is_file():
            outcome = joblib.load(result)
        else:
            tail = (process.stderr or process.stdout).strip().splitlines()
            outcome = {"status": "failed", "error": tail[-1][:500] if tail else f"Worker exit {process.returncode}"}
    return {**outcome, "seconds": round(time.perf_counter() - start, 3)}


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:])
    try:
        outcome = evaluate(joblib.load(source))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        outcome = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    joblib.dump(outcome, destination)
