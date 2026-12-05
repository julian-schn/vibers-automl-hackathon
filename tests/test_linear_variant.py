"""Linear pipeline variant (issue #14) and the shared leakage test for both variants."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import ROOT
from src.features.variants import ONEHOT_MAX_LEVELS, LinearEncoder, make_preprocessor
from src.models.train_cv import build_pipeline, train_cv
from src.pipeline.profile import detect_date_columns

LR = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
TRAIN_CSV = ROOT / "data" / "train.csv"


def _folds(y, k=3):
    folds = np.zeros(len(y), dtype=int)
    for i, (_, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = i
    return folds


def test_unknown_variant_rejected():
    with pytest.raises(ValueError, match="unknown pipeline variant"):
        make_preprocessor("forest")


def test_linear_output_is_finite_dense_and_encoded(tiny_df):
    X = tiny_df.drop(columns=["row_id", "label"])
    X["store"] = [f"S{i % 40:02d}" for i in range(len(X))]  # 40 levels -> target encoding
    X.loc[X.index[:20], "qty"] = np.nan
    pre = make_preprocessor("linear", {"drop": ["constant"], "date_columns": ["start_date", "end_date"]})
    out = pre.fit_transform(X, tiny_df["label"])
    assert isinstance(out, np.ndarray) and np.isfinite(out).all()
    enc = pre.named_steps["encode"]
    assert "category" in enc.low_card_cols_ and "store" in enc.high_card_cols_
    names = list(enc.get_feature_names_out())
    assert any(n.startswith("onehot__category_") for n in names)
    assert any(n.startswith("target__store") for n in names)
    assert any("missingindicator" in n for n in names)  # SimpleImputer(add_indicator=True)


def test_cardinality_threshold_is_inclusive():
    X = pd.DataFrame({"a": [f"L{i}" for i in range(ONEHOT_MAX_LEVELS)] * 4,
                      "b": [f"L{i}" for i in range(ONEHOT_MAX_LEVELS + 1)] * 3 + ["L0"] * 12})
    y = ["p", "q"] * 30
    enc = LinearEncoder().fit(X, y)
    assert enc.low_card_cols_ == ["a"] and enc.high_card_cols_ == ["b"]


@pytest.mark.parametrize("variant", ["tree", "linear"])
def test_leakage_shared(tiny_df, variant):
    """Target never a feature, transforms learn on the train fold only, unseen levels don't crash."""
    X = tiny_df.drop(columns=["row_id", "label"])
    y = tiny_df["label"]
    train, val = X.iloc[:400].copy(), X.iloc[400:].copy()
    train["category"] = np.where(np.arange(400) % 2, "X", "Y")  # "Z" only appears in validation
    val.loc[val.index[:5], "category"] = "NEVER_SEEN"
    feats = {"drop": ["constant"], "date_columns": ["start_date", "end_date"]}
    est = LR if variant == "linear" else __import__("lightgbm").LGBMClassifier(n_estimators=20, verbose=-1,
                                                                              random_state=42)
    model = build_pipeline(est, feats, variant).fit(train, y.iloc[:400])

    # target not in the feature space
    names = [str(n) for n in model.named_steps["features"].get_feature_names_out()]
    assert not any("label" in n for n in names)

    # categories learned on the train fold only
    gen = model.named_steps["features"]
    gen = gen.named_steps["generate"] if variant == "linear" else gen
    assert gen.categories_["category"] == ["X", "Y"]
    if variant == "linear":
        onehot = model.named_steps["features"].named_steps["encode"].ct_.named_transformers_["onehot"]
        assert "Z" not in onehot.categories_[0] and "NEVER_SEEN" not in onehot.categories_[0]
        scaler = model.named_steps["features"].named_steps["encode"].ct_.named_transformers_["num"]["scale"]
        qty_idx = list(model.named_steps["features"].named_steps["encode"].num_cols_).index("qty")
        assert scaler.mean_[qty_idx] == pytest.approx(train["qty"].mean(), rel=1e-5)

    # unseen category in validation does not crash
    proba = model.predict_proba(val)
    assert proba.shape == (len(val), 3) and np.isfinite(proba).all()


def test_logreg_on_wine_cv():
    data = load_wine(as_frame=True)
    X, y = data.data, data.target.map(lambda k: f"cultivar_{k}")
    res = train_cv(X, y, _folds(y), {}, {}, variant="linear", estimator=LR)
    assert res.variant == "linear"
    assert res.metrics["macro_f1"] > 0.9


@pytest.mark.skipif(not TRAIN_CSV.exists(), reason="retail data not available")
def test_logreg_on_retail_sample_cv():
    df = pd.read_csv(TRAIN_CSV)
    df, _ = train_test_split(df, train_size=3000, stratify=df["contact"], random_state=42)
    y = df["contact"]
    X = df.drop(columns=["contact", "row_id"])
    feats = {"date_columns": detect_date_columns(X)}
    res = train_cv(X, y, _folds(y), {}, feats, variant="linear", estimator=LR)
    assert res.oof_proba.shape == (len(y), y.nunique())
    assert np.isfinite(res.oof_proba).all()
    assert res.metrics["macro_f1"] > 0.2  # well above chance for 16 classes
