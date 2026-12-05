"""Phase 4 step 6: one per-class weight vector for Macro-F1 (Beschluss #12).

Label = ``argmax(p * w)`` on the (unweighted) probabilities. ``w`` is found by coordinate ascent
over a fixed grid, maximising Macro-F1 on the OOF probabilities. No per-class thresholds and no
calibration. ``confirm_weights`` cross-fits ``w`` (fit on the other folds, score on the held-out
fold) so the gain is measured on rows the vector never saw.

``macro_f1`` is only the fast inner objective (thousands of evaluations); it equals
sklearn's macro F1 over the labels present in y_true or y_pred, and the numbers we report
still come from ``src.evaluation.score``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

GRID = np.geomspace(0.25, 4.0, 17)  # candidate weights per class (1.0 is on the grid)
ROUNDS = 3                          # passes over all classes; stops early without improvement


def macro_f1(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    tp = np.bincount(y[y == pred], minlength=k)
    t, p = np.bincount(y, minlength=k), np.bincount(pred, minlength=k)
    present = (t + p) > 0
    return float((2 * tp[present] / (t[present] + p[present])).mean())


def weighted_argmax(proba: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    return (proba if w is None else proba * w).argmax(1)


def fit_weights(proba: np.ndarray, y: np.ndarray, grid: np.ndarray = GRID, rounds: int = ROUNDS) -> np.ndarray:
    """Coordinate ascent: for each class pick the grid value that maximises Macro-F1 (ties keep the current)."""
    k = proba.shape[1]
    w = np.ones(k)
    best = macro_f1(y, weighted_argmax(proba, w), k)
    for _ in range(rounds):
        improved = False
        for c in range(k):
            cur = w[c]
            for g in grid:
                w[c] = g
                s = macro_f1(y, weighted_argmax(proba, w), k)
                if s > best + 1e-12:
                    best, cur, improved = s, g, True
            w[c] = cur
        if not improved:
            break
    return w


def confirm_weights(proba: np.ndarray, y: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    """Cross-fit: ``w`` fit on the other folds' OOF rows, applied to the held-out fold.

    Returns Macro-F1 before (plain argmax) and after (held-out weighted), the gain, and the
    vector fit on all OOF rows (the one that would be deployed) with its in-sample score.
    """
    k = proba.shape[1]
    held = np.empty(len(y), dtype=int)
    for f in sorted(set(folds)):
        tr, va = folds != f, folds == f
        held[va] = weighted_argmax(proba[va], fit_weights(proba[tr], y[tr]))
    w = fit_weights(proba, y)
    before = macro_f1(y, weighted_argmax(proba, None), k)
    after = macro_f1(y, held, k)
    return {"weights": w, "before": before, "heldout": after, "gain": after - before,
            "in_sample": macro_f1(y, weighted_argmax(proba, w), k)}


def predict_labels(model, X, class_weights: dict[str, float] | None = None) -> np.ndarray:
    """Labels for deployment/prediction: ``argmax(p * w)``; probabilities themselves stay unweighted."""
    proba = model.predict_proba(X)
    classes = np.asarray(model.classes_)
    return classes[weighted_argmax(proba, weight_vector(classes, class_weights))]


def weight_vector(classes, class_weights: dict[str, float] | None) -> np.ndarray | None:
    if not class_weights:
        return None
    return np.array([float(class_weights.get(str(c), 1.0)) for c in classes])
