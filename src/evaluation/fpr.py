"""False positive rate per class and macro (the jury reports it next to Macro-F1).

FPR_c = FP_c / (FP_c + TN_c): share of rows that are NOT class c but were predicted as c.
Wraps the confusion matrix; the official metrics in baseline/evaluate.py stay untouched.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


def fpr(y_true, y_pred, labels: list[str]) -> dict:
    """Return ``{"per_class": {label: fpr}, "macro": mean over classes}``, rounded to 6 digits."""
    cm = confusion_matrix(list(map(str, y_true)), list(map(str, y_pred)), labels=[str(c) for c in labels])
    total = cm.sum()
    fp = cm.sum(axis=0) - np.diag(cm)          # predicted as c, true is another class
    tn = total - cm.sum(axis=1) - fp           # neither true c nor predicted c
    denom = fp + tn
    per = np.divide(fp, denom, out=np.zeros(len(labels), dtype=float), where=denom > 0)
    return {"per_class": {str(c): round(float(v), 6) for c, v in zip(labels, per)},
            "macro": round(float(per.mean()), 6) if len(per) else 0.0}
