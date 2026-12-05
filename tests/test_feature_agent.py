"""Feature agent JSON spec, ablation and G3 leakage checks (issue #13)."""

import numpy as np
import pandas as pd
import pytest

from src.agents.base import AgentContext
from src.features.checks import leakage_checks
from src.features.spec import FeatureOp, FeatureSpec, apply_ops, validate_ops
from src.features.transforms import TabularFeatures
from src.pipeline.folds import make_folds
from src.pipeline.profile import build_profile

TYPES = {"start_date": "date", "end_date": "date", "qty": "numeric", "price": "numeric", "category": "categorical"}


def test_validate_rejects_unknown_columns_and_wrong_types():
    ops = [
        FeatureOp(op="ratio", a="qty", b="price"),
        FeatureOp(op="ratio", a="qty", b="nope"),                 # unknown column
        FeatureOp(op="date_diff", a="qty", b="end_date"),         # not two dates
        FeatureOp(op="eq_flag", a="qty", b="qty"),                # same column
        FeatureOp(op="is_value", a="category"),                   # no value
        FeatureOp(op="ratio", a="qty", b="price"),                # duplicate
    ]
    ok, rejected = validate_ops(ops, TYPES)
    assert [o.name for o in ok] == ["llm__ratio__qty__price"]
    assert len(rejected) == 5
    assert "unknown" in rejected[0][1]


def test_apply_ops_executes_every_op():
    X = pd.DataFrame({"start_date": ["2024-01-01", "2024-01-10"], "end_date": ["2024-01-05", None],
                      "qty": [10, 4], "price": [2, 0], "category": ["X", "Y"]})
    ops = [FeatureOp(op="date_diff", a="start_date", b="end_date"), FeatureOp(op="ratio", a="qty", b="price"),
           FeatureOp(op="eq_flag", a="qty", b="price"), FeatureOp(op="is_value", a="category", value="Y")]
    out = apply_ops(X, [o.model_dump(exclude={"reason"}) for o in ops], {"start_date": "%Y-%m-%d", "end_date": "%Y-%m-%d"})
    assert out["llm__date_diff__start_date__end_date"].tolist()[0] == 4 and pd.isna(out["llm__date_diff__start_date__end_date"].iloc[1])
    assert out["llm__ratio__qty__price"].iloc[0] == 5 and pd.isna(out["llm__ratio__qty__price"].iloc[1])  # /0 -> NaN
    assert out["llm__eq_flag__qty__price"].tolist() == [0, 0]
    assert out["llm__is_value__category__Y"].tolist() == [0, 1]


def test_extra_ops_run_inside_tabular_features(tiny_df):
    X = tiny_df.drop(columns=["row_id", "label"])
    op = FeatureOp(op="ratio", a="qty", b="flag").model_dump(exclude={"reason"})
    t = TabularFeatures(date_columns=["start_date", "end_date"], extra=[op]).fit(X)
    assert "llm__ratio__qty__flag" in t.transform(X)
    assert t.feature_origins()["llm__ratio__qty__flag"] == "llm"


def test_leakage_checks_pass_and_catch_a_target_copy(tiny_df):
    X, y = tiny_df.drop(columns=["row_id", "label"]), tiny_df["label"]
    folds = make_folds(y, build_profile(tiny_df, "label", "row_id").cv_strategy, None, n_splits=3)
    plan = {"date_columns": ["start_date", "end_date"]}
    assert all(leakage_checks(X, y, folds, plan).values())
    leaky = leakage_checks(X.assign(label_copy=y), y, folds, plan)
    assert leaky["no_feature_equals_target"] is False
    assert leakage_checks(X.assign(label=y), y, folds, plan)["target_not_in_features"] is False


@pytest.fixture
def ratio_df() -> pd.DataFrame:
    """The label depends on a ratio of two columns, which a tree only approximates from the raw columns."""
    rng = np.random.default_rng(42)
    n = 900
    a, b = rng.lognormal(0, 1, n), rng.lognormal(0, 1, n)
    return pd.DataFrame({"row_id": [f"R{i}" for i in range(n)], "a": a.round(3), "b": b.round(3),
                         "category": rng.choice(["X", "Y", "Z"], n),
                         "label": np.where(a / b > 1.5, "high", np.where(a / b < 0.5, "low", "mid"))})


def test_llm_proposals_are_ablated_and_only_useful_ones_kept(ratio_df, monkeypatch):
    import src.agents.base as base
    from src.agents.feature import plan_features

    class FakeLLM:
        model = "fake-model"
        max_tokens = 0

        def __init__(self):
            self.transcript = []

        def chat_json(self, system, user, schema, meter=None):
            assert "a" in user and "0.123" not in user        # profile view only, no raw rows
            self.transcript.append({"model": self.model, "system": system, "user": user, "response": "{}", "tokens": 1})
            return FeatureSpec(features=[
                FeatureOp(op="ratio", a="a", b="b", reason="label looks like a ratio"),
                FeatureOp(op="is_value", a="category", value="never", reason="useless on purpose"),
                FeatureOp(op="ratio", a="a", b="missing_col", reason="invalid"),
            ])

    monkeypatch.setattr(base, "get_llm", lambda agent: FakeLLM())
    profile = build_profile(ratio_df, "label", "row_id")
    X, y = ratio_df.drop(columns=["row_id", "label"]), ratio_df["label"]
    folds = make_folds(y, profile.cv_strategy, None, n_splits=3)
    decisions, ablation = [], []
    plan = plan_features(profile, AgentContext(on_decision=decisions.append), X=X, y=y, folds=folds,
                         ablation_out=ablation)

    kept = [op["b"] or op["value"] for op in plan["extra"]]
    assert kept == ["b"]                                           # ratio kept, is_value discarded
    by_name = {r["name"]: r for r in ablation}
    assert by_name["llm__ratio__a__b"]["delta"] > 0.002
    assert by_name["llm__is_value__category__never"]["delta"] < 0.002
    d = next(x for x in decisions if x.title == "Test LLM feature hypotheses")
    assert d.source == "llm" and d.llm[0].model == "fake-model"
    assert any("rejected ratio(a, missing_col)" in r for r in d.rationale)
    TabularFeatures(**plan).fit(X)                                 # plan stays valid TabularFeatures options


def test_no_llm_means_no_extra_features_and_no_ablation(ratio_df, outputs):
    from src.agents.feature import plan_features

    profile = build_profile(ratio_df, "label", "row_id")
    X, y = ratio_df.drop(columns=["row_id", "label"]), ratio_df["label"]
    ablation = []
    plan = plan_features(profile, AgentContext(), X=X, y=y, folds=np.zeros(len(X), dtype=int), ablation_out=ablation)
    assert plan["extra"] == [] and ablation == []
