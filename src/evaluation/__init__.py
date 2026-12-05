"""Adapt model predictions to the challenge's official evaluation script."""

from __future__ import annotations

from baseline.evaluate import evaluate_predictions


def score(labels, predictions) -> dict:
    truth = {str(index): str(label) for index, label in enumerate(labels)}
    guesses = {str(index): str(label) for index, label in enumerate(predictions)}
    return evaluate_predictions(truth, guesses)


def error_analysis(labels, predictions) -> dict:
    """Summarize misclassifications on the same holdout as the official score."""
    from sklearn.metrics import confusion_matrix

    ordered_labels = sorted(set(labels).union(predictions))
    matrix = confusion_matrix(labels, predictions, labels=ordered_labels)
    total = int(matrix.sum())
    false_positive_rates = {}
    for index, label in enumerate(ordered_labels):
        false_positives = int(matrix[:, index].sum() - matrix[index, index])
        negatives = total - int(matrix[index, :].sum())
        false_positive_rates[label] = round(false_positives / negatives, 6) if negatives else None
    return {
        "labels": ordered_labels,
        "confusion_matrix": matrix.tolist(),
        "false_positive_rate": false_positive_rates,
    }


def deployment_decision(winner_f1: float, beats_both: bool, target: float | None) -> dict:
    reasons = []
    if not beats_both:
        reasons.append("baseline_not_beaten")
    target_met = winner_f1 >= target if target is not None else None
    if target_met is False:
        reasons.append("holdout_target_missed")
    return {
        "status": "review" if reasons else "go",
        "reasons": reasons,
        "target_met_on_holdout": target_met,
    }
