"""Official evaluation script for the Retail Replenishment Contact Routing challenge.

Uses only the Python standard library so it runs anywhere with zero setup.

Usage:
    python baseline/evaluate.py --y-true val_labels.csv --y-pred val_predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

TARGET_COL = "contact"


def load_label_csv(path: Path, name: str) -> dict[str, str]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{name} is empty.")
        missing = {"row_id", TARGET_COL} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
        mapping: dict[str, str] = {}
        for row in reader:
            rid = (row["row_id"] or "").strip()
            val = (row[TARGET_COL] or "").strip()
            if not rid:
                raise ValueError(f"{name} contains an empty row_id.")
            if not val:
                raise ValueError(f"{name} contains an empty {TARGET_COL} for row_id={rid!r}.")
            if rid in mapping:
                raise ValueError(f"{name} contains duplicate row_id={rid!r}.")
            mapping[rid] = val
    return mapping


def evaluate_predictions(y_true_map: dict[str, str], y_pred_map: dict[str, str]) -> dict:
    if len(y_true_map) != len(y_pred_map):
        raise ValueError(
            f"Row count mismatch: y_true has {len(y_true_map)} rows, y_pred has {len(y_pred_map)} rows."
        )
    if set(y_true_map.keys()) != set(y_pred_map.keys()):
        raise ValueError("row_id alignment mismatch between y_true and y_pred.")

    classes = sorted(set(y_true_map.values()) | set(y_pred_map.values()))
    true_classes = sorted(set(y_true_map.values()))

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()
    correct = 0

    for rid, yt in y_true_map.items():
        yp = y_pred_map[rid]
        support[yt] += 1
        if yt == yp:
            tp[yt] += 1
            correct += 1
        else:
            fn[yt] += 1
            fp[yp] += 1

    total = len(y_true_map)
    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    recalls: list[float] = []
    weighted_f1_sum = 0.0

    for c in classes:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support[c],
        }
        if c in true_classes:
            f1s.append(f1)
            recalls.append(rec)
            weighted_f1_sum += f1 * support[c]

    metrics = {
        "rows_evaluated": total,
        "macro_f1": round(sum(f1s) / len(f1s), 6),
        "balanced_accuracy": round(sum(recalls) / len(recalls), 6),
        "weighted_f1": round(weighted_f1_sum / total, 6),
        "accuracy": round(correct / total, 6),
    }
    return {"metrics": metrics, "per_class": per_class}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Retail Replenishment Contact Routing predictions.")
    parser.add_argument("--y-true", required=True, type=Path, help="CSV with row_id,contact")
    parser.add_argument("--y-pred", required=True, type=Path, help="CSV with row_id,contact")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save metrics JSON")
    args = parser.parse_args()

    y_true_map = load_label_csv(args.y_true, "y_true")
    y_pred_map = load_label_csv(args.y_pred, "y_pred")
    result = evaluate_predictions(y_true_map, y_pred_map)

    print("=== Evaluation Summary ===")
    for k, v in result["metrics"].items():
        print(f"  {k:20s}: {v}")
    print("\n=== Per-Class Report ===")
    print(f"  {'class':10s} {'precision':>10s} {'recall':>10s} {'f1':>10s} {'support':>10s}")
    for c, stats in result["per_class"].items():
        print(
            f"  {c:10s} {stats['precision']:10.4f} {stats['recall']:10.4f} "
            f"{stats['f1']:10.4f} {stats['support']:10d}"
        )

    if args.json_out:
        args.json_out.write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
