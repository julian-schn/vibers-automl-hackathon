"""Phase 2 step 7: the compact profile view that is the only thing an LLM sees about the data.

``profile.json`` keeps every statistic for the scripts. LLM prompts get ``profile_for_llm(profile)``
instead: top-N columns by signal plus target, quality, scope and CV summaries, under a token budget.

Token estimate: ``len(compact_json) / 4`` (CHARS_PER_TOKEN). Four characters per token is the usual
rule of thumb for English/JSON with BPE tokenizers; it slightly overestimates for short column names
and numbers, so a view that fits the estimate fits the real tokenizer with some margin. No tokenizer
dependency, and the number is the same for every provider.

No raw cell values go in: only column names, class names of the target, counts and ratios.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any

from src.schemas.profile import Profile

CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 4000
TOP_CLASSES = 10
COLUMN_FIELDS = ["name", "type", "role", "missing", "cardinality", "mi"]


def estimate_tokens(obj: Any) -> int:
    """Token estimate of ``obj`` as compact JSON: characters / CHARS_PER_TOKEN, rounded up."""
    return math.ceil(len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False)) / CHARS_PER_TOKEN)


def _ordered_columns(p: Profile) -> list:
    """Columns by signal: mutual-information ranking first, then the rest (drop candidates have no MI)."""
    by_name = {c.name: c for c in p.columns}
    ranked = [by_name[n] for n in p.signal_ranking if n in by_name]
    seen = {c.name for c in ranked}
    rest = sorted((c for c in p.columns if c.name not in seen), key=lambda c: -(c.mutual_info or 0))
    return ranked + rest


def _target(p: Profile, top: int) -> dict[str, Any]:
    t = p.target
    dist = sorted(t.distribution.items(), key=lambda kv: -kv[1])
    out: dict[str, Any] = {"name": t.name, "n_classes": t.n_classes, "imbalance_ratio": t.imbalance_ratio,
                           "metric_reco": t.metric_reco, "top_classes": dict(dist[:top])}
    if len(dist) > top:
        rest = [v for _, v in dist[top:]]
        out["other_classes"] = {"n": len(rest), "share": round(sum(rest), 4), "smallest": min(rest)}
    return out


def _quality(p: Profile, cap: int) -> dict[str, Any]:
    q = p.quality
    out: dict[str, Any] = {
        "near_constant": len(q.near_constant),
        "duplicate_column_groups": len(q.duplicate_columns),
        "missing_patterns": len(q.missing_patterns),
        "leakage_suspects": q.leakage_suspects[:cap],
        "missing_target_rows": q.missing_target,
        "duplicate_rows": p.duplicates.exact_rows,
        "duplicate_groups_with_label_conflict": p.duplicates.conflicting_label_groups,
        "drop_candidates": dict(Counter(d.reason for d in p.drop_candidates)),
    }
    if (ov := q.test_overlap) is not None:
        unseen = sorted(ov.unseen_share.items(), key=lambda kv: -kv[1])[:cap]
        out["test"] = {"rows": ov.test_rows, "rows_in_train": ov.rows_in_train, "unseen_share_top": dict(unseen)}
    if q.drift_auc is not None:
        out["drift_auc"] = q.drift_auc
    return out


def _view(p: Profile, n_cols: int, n_classes: int, cap: int) -> dict[str, Any]:
    cols = _ordered_columns(p)
    shown, omitted = cols[:n_cols], cols[n_cols:]
    sc = p.scope
    view: dict[str, Any] = {
        "dataset": {"n_rows": p.n_rows, "n_cols": p.n_cols},
        "scope": {"rows_used": sc.rows_used, "sampled": sc.sampled, "reason": sc.reason} if sc else None,
        "target": _target(p, n_classes),
        "cv_strategy": p.cv_strategy.model_dump(),
        "quality": _quality(p, cap),
        "columns": {
            "fields": COLUMN_FIELDS,
            "rows": [[c.name, c.type, c.role, c.missing_ratio, c.cardinality, c.mutual_info] for c in shown],
        },
        "hypotheses": p.hypotheses[:cap],
    }
    if omitted:
        view["columns_omitted"] = {"n": len(omitted), "types": dict(Counter(c.type for c in omitted)),
                                   "roles": dict(Counter(c.role for c in omitted))}
    return view


def profile_for_llm(profile: Profile, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    """Compact view of ``profile`` that fits ``max_tokens`` (estimated, see module doc).

    Shrinks the number of columns first (lowest signal goes first), then the class list, then the
    capped lists (leakage suspects, unseen test shares, hypotheses). ``token_estimate`` is the size
    of the returned dict including that field.
    """
    n_cols, n_classes, cap = len(profile.columns), TOP_CLASSES, 5
    while True:
        view = _view(profile, n_cols, n_classes, cap)
        view["token_estimate"] = max_tokens  # placeholder as wide as any value that can pass
        view["token_estimate"] = estimate_tokens(view)
        if view["token_estimate"] <= max_tokens:
            return view
        if n_cols > 0:
            n_cols = max(0, n_cols - max(1, n_cols // 10))
        elif n_classes > 3:
            n_classes -= 1
        elif cap > 0:
            cap -= 1
        else:
            return view  # nothing left to cut: only scalars and reason strings remain
