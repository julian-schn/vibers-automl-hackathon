"""Phase 2 step 7 (issue #11): compact LLM view of the profile."""

import json

import numpy as np
import pandas as pd

from src.pipeline.llm_view import estimate_tokens, profile_for_llm
from src.pipeline.profile import build_profile


def _wide_frame(n_cols: int = 200, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    label = rng.choice([f"CLASS_{i:02d}" for i in range(20)], size=n)
    cols = {}
    for i in range(n_cols):
        name = f"feature_with_a_rather_long_name_{i:03d}"
        if i % 3 == 0:
            cols[name] = rng.normal(size=n)
        elif i % 3 == 1:
            cols[name] = rng.choice(["a", "b", "c", None], size=n)
        else:
            cols[name] = rng.integers(0, 10, n)
    return pd.DataFrame(cols).assign(label=label)


def test_llm_view_of_200_columns_stays_under_the_limit():
    p = build_profile(_wide_frame(), "label", mi_sample=400)
    view = profile_for_llm(p, max_tokens=4000)
    assert view["token_estimate"] <= 4000
    assert estimate_tokens(view) <= 4000
    shown = [r[0] for r in view["columns"]["rows"]]
    assert 0 < len(shown) < 200
    assert view["columns_omitted"]["n"] == 200 - len(shown)
    assert shown == p.signal_ranking[:len(shown)]                    # highest signal first
    assert view["target"]["n_classes"] == 20 and len(view["target"]["top_classes"]) <= 10
    assert profile_for_llm(p, max_tokens=1500)["token_estimate"] <= 1500


def test_llm_view_has_no_raw_cell_values(tiny_df):
    p = build_profile(tiny_df, "label", "row_id")
    text = json.dumps(profile_for_llm(p))
    for raw in ("TR_000001", "OPT", "2021-01-", "W001"):
        assert raw not in text
    assert len(profile_for_llm(p)["columns"]["rows"]) == len(p.columns)   # small frame: every column fits
