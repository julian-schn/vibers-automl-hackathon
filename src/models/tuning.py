"""Phase 4 step 5: deterministic Optuna tuning on the fixed folds (Beschluss #15).

- TPE sampler with ``seed``, a fixed ``n_trials`` per preset (``tune_trials``), trials run one
  after another (``n_jobs=1`` on the study). ``timeout`` and ``should_stop`` are only an
  emergency brake tied to the remaining compute budget.
- LightGBM trials set ``deterministic=True`` + ``force_col_wise=True``: LightGBM documents this
  pair as giving identical results for identical inputs, also with several threads, so a trial
  keeps ``n_jobs=-1`` instead of the much slower ``n_jobs=1``.
- No pruning: with a handful of trials per model the median pruner has too few finished trials
  to act on, and a pruned trial would leave a half-scored line in experiments.jsonl.
- Objective = CV Macro-F1 of ``train_cv`` on the same folds as screening.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna
import pandas as pd

from src.models.portfolio import build_estimator
from src.models.train_cv import CVResult, train_cv

optuna.logging.set_verbosity(optuna.logging.WARNING)

TUNABLE = ("lightgbm", "logreg", "extratrees", "catboost")


def suggest(name: str, trial: optuna.Trial, base: dict[str, Any], preset: dict[str, Any]) -> dict[str, Any]:
    """Screening params of ``name`` with a small, model-specific search space on top."""
    p = dict(base)
    if name == "lightgbm":
        p.update(num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
                 learning_rate=trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 3, 30, log=True),
                 colsample_bytree=trial.suggest_float("feature_fraction", 0.5, 1.0),  # sklearn name
                 reg_lambda=trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),   # sklearn name
                 deterministic=True, force_col_wise=True)
    elif name == "logreg":
        p["C"] = trial.suggest_float("C", 1e-2, 1e2, log=True)
    elif name == "extratrees":
        p.update(max_features=trial.suggest_float("max_features", 0.1, 1.0),
                 min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 8))
    elif name == "catboost":
        p.update(depth=trial.suggest_int("depth", 4, 8),
                 learning_rate=trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
                 iterations=min(int(p.get("iterations", 100)), int(preset.get("catboost_iterations", 100))))
    else:
        raise KeyError(f"no search space for {name!r}")
    return p


@dataclass
class TuneResult:
    model: str
    trials: list[CVResult] = field(default_factory=list)
    stopped: bool = False  # emergency brake hit before n_trials

    @property
    def best(self) -> CVResult | None:
        """Best trial by CV Macro-F1; ties go to the earlier trial."""
        if not self.trials:
            return None
        return max(enumerate(self.trials), key=lambda t: (t[1].metrics["macro_f1"], -t[0]))[1]


def tune(name: str, variant: str, base_params: dict[str, Any], X: pd.DataFrame, y: pd.Series,
         folds: np.ndarray, features: dict[str, Any], n_trials: int, preset: dict[str, Any], seed: int = 42,
         timeout: float | None = None, should_stop: Callable[[], bool] = lambda: False,
         on_trial: Callable[[int, CVResult], None] | None = None) -> TuneResult:
    out = TuneResult(model=name)
    if n_trials <= 0:
        return out
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

    def objective(trial: optuna.Trial) -> float:
        params = suggest(name, trial, base_params, preset)
        res = train_cv(X, y, folds, params, features, seed=seed, variant=variant,
                       estimator=build_estimator(name, params))
        res.model = name
        out.trials.append(res)
        if on_trial:
            on_trial(trial.number, res)
        return res.metrics["macro_f1"]

    def brake(study: optuna.Study, _trial) -> None:
        if should_stop():
            out.stopped = True
            study.stop()

    study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[brake], n_jobs=1,
                   catch=(ValueError, RuntimeError))
    if timeout is not None and len(out.trials) < n_trials:
        out.stopped = True
    return out
