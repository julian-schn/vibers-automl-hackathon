"""CPU-friendly reference baseline for the Retail Replenishment Contact Routing challenge.

Runs a stratified 80/20 local validation split on data/train.csv, reports both:
  1. Majority-class DummyClassifier (trivial lower bound)
  2. Default DecisionTreeClassifier (simple ML baseline to beat)

Also fits on the full training set and writes baseline_predictions.csv for data/test_features.csv.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

PACKAGE_DIR = Path(__file__).resolve().parent.parent
TRAIN_CSV = PACKAGE_DIR / "data" / "train.csv"
TEST_CSV = PACKAGE_DIR / "data" / "test_features.csv"
PRED_OUT = PACKAGE_DIR / "baseline" / "baseline_predictions.csv"
TARGET_COL = "contact"

DATE_COLS = [
    "catalog_approval_date",
    "compliance_check_date",
    "store_delivery_date",
    "agreement_start_date",
    "agreement_end_date",
    "sku_activation_date",
    "listing_effective_date",
    "wave_lock_date",
]


def preprocess_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in DATE_COLS:
        if col in out.columns:
            dt = pd.to_datetime(out[col], errors="coerce")
            out[col] = (dt - pd.Timestamp("1970-01-01")).dt.days
    return out


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="constant", fill_value=-1), num_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        (
                            "encode",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", DecisionTreeClassifier(max_depth=20, random_state=42)),
        ]
    )


def score_predictions(name: str, y_true: pd.Series, y_pred) -> None:
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    w_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    print(
        f"  {name:24s} | Macro-F1={macro_f1:.4f} | BalancedAcc={bal_acc:.4f} "
        f"| Weighted-F1={w_f1:.4f} | Acc={acc:.4f}"
    )


def main() -> None:
    t0 = time.perf_counter()
    train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
    test_df = pd.read_csv(TEST_CSV, low_memory=False)

    y = train_df[TARGET_COL].astype(str)
    X = preprocess_dates(train_df.drop(columns=["row_id", TARGET_COL]))
    X_test = preprocess_dates(test_df.drop(columns=["row_id"]))

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print("=== Local Validation Benchmarks (80/20 stratified split of train.csv) ===")
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    score_predictions("Dummy (most_frequent)", y_val, dummy.predict(X_val))

    dt_pipe = build_pipeline(X_tr)
    dt_pipe.fit(X_tr, y_tr)
    score_predictions("DecisionTree (depth=20)", y_val, dt_pipe.predict(X_val))

    # Fit on full train.csv and generate sample test predictions
    full_pipe = build_pipeline(X)
    full_pipe.fit(X, y)
    test_preds = full_pipe.predict(X_test)
    sub = pd.DataFrame({"row_id": test_df["row_id"], TARGET_COL: test_preds})
    sub.to_csv(PRED_OUT, index=False)

    elapsed = time.perf_counter() - t0
    print(f"\nWrote {len(sub):,} test predictions to {PRED_OUT} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
