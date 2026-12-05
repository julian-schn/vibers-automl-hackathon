"""Optional, bounded language-model decisions on structured inputs."""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from decimal import Decimal
from dataclasses import dataclass, field
from urllib.request import Request, urlopen

from src.openrouter import API_URL, API_URLS, DEFAULT_MODEL, BudgetError, prepare_request, usd_amount


@dataclass
class Agents:
    model: str | None = None
    review_model: str | None = None
    openrouter: bool = False
    events: list[dict] = field(default_factory=list, init=False)
    usage: dict = field(
        default_factory=lambda: {
            "requests": 0, "input_tokens": 0, "output_tokens": 0, "requests_with_usage": 0,
            "openrouter_requests": 0, "requests_with_cost": 0, "cost_usd": 0.0,
        },
        init=False,
    )

    def _ask(
        self, phase: str, instructions: str, summary: dict, *, seconds_left: float | None = None,
    ) -> dict | None:
        endpoint = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        use_openrouter = self.openrouter or endpoint in API_URLS
        review_model = self.review_model
        if use_openrouter and not review_model:
            review_model = os.getenv("OPENROUTER_REVIEW_MODEL")
        model = review_model if phase == "reviewer" and review_model else self.model
        if self.openrouter and not model:
            model = os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL
        if not model or (seconds_left is not None and seconds_left <= 0):
            return None

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(summary, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": 400,
        }
        started = time.perf_counter()
        event = {"agent": phase, "mode": "request", "model": model}
        if use_openrouter:
            event["provider"] = "openrouter"
        self.events.append(event)
        try:
            timeout = min(15.0, seconds_left) if seconds_left is not None else 15.0
            if use_openrouter:
                router_endpoint = endpoint if endpoint in API_URLS else API_URL
                request, timeout, budget = prepare_request(payload, timeout, router_endpoint)
                event.update(budget)
                self.usage["openrouter_requests"] += 1
            else:
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    event.update(status="fallback", reason="missing_api_key")
                    return None
                request = Request(
                    f"{endpoint}/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                )
            self.usage["requests"] += 1
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response)
            usage = result.get("usage")
            if isinstance(usage, dict):
                if use_openrouter and (cost := usd_amount(usage.get("cost"))) is not None:
                    event["cost_usd"] = float(cost)
                    self.usage["cost_usd"] = float(Decimal(str(self.usage["cost_usd"])) + cost)
                    self.usage["requests_with_cost"] += 1
                event["input_tokens"] = int(usage.get("prompt_tokens") or 0)
                event["output_tokens"] = int(usage.get("completion_tokens") or 0)
                self.usage["input_tokens"] += event["input_tokens"]
                self.usage["output_tokens"] += event["output_tokens"]
                self.usage["requests_with_usage"] += 1
            answer = json.loads(result["choices"][0]["message"]["content"])
            if not isinstance(answer, dict):
                raise ValueError("Expected a JSON object")
            event["status"] = "received"
            return answer
        except BudgetError as error:
            event.update(status="fallback", reason=str(error))
            return None
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            event.update(status="fallback", reason=type(error).__name__)
            return None
        finally:
            event["seconds"] = round(time.perf_counter() - started, 3)

    def requirements(self, prompt: str, columns: list[str]) -> dict:
        mentioned = [
            column for column in columns
            if re.search(rf"(?<!\w){re.escape(column)}(?!\w)", prompt, re.IGNORECASE)
        ]
        # Handle a bare column or an explicit short prediction command locally.
        if len(mentioned) == 1:
            name = mentioned[0].casefold()
            command = prompt.strip().rstrip(".!?").casefold().removeprefix("bitte ")
            if command in {name, f"sage {name} voraus", f"{name} vorhersagen", f"predict {name}"}:
                return {"target": mentioned[0]}
        answer = self._ask(
            "requirements",
            'Map the user description to supervised classification. Return JSON with keys '
            '"target", "id_column", "group_column", and "time_column". Values are exact provided '
            'column names or null. Use null for uncertain roles. A group or time column should be '
            'set only when the user explicitly requests group-aware or temporal validation.',
            {"description": prompt[:1200], "columns": columns},
        )
        roles = ("target", "id_column", "group_column", "time_column")
        if answer:
            resolved = {role: answer.get(role) if answer.get(role) in columns else None for role in roles}
            if resolved["target"]:
                return resolved
        return {"target": mentioned[0] if len(mentioned) == 1 else None}

    def plan(
        self, profile: dict, candidates: dict, limit: int, *,
        incumbent: dict | None = None, seconds_left: float | None = None,
    ) -> list[str]:
        counts = sorted(profile["class_counts"].values(), reverse=True)
        columns = profile["features"]
        ranked = sorted(
            columns,
            key=lambda item: (item.get("role") in {"group", "time"}, item["distinct"], item["missing"]),
            reverse=True,
        )
        features = [
            {key: item[key] for key in ("kind", "role", "missing", "distinct", "constant", "dominant_share") if key in item}
            for item in ranked[:20]
        ]
        answer = self._ask(
            "planner",
            'You plan CPU tabular classification trials scored by development-fold macro-F1. '
            'Compare the incumbent with compatible configurations in the catalog. Consider class support '
            'and categorical handling. Return only {"candidates":["candidate_id"],"reason":"short hypothesis"}. '
            'Select unique IDs from the catalog, up to limit.',
            {
                "data": {
                    "rows": profile["rows"], "feature_count": profile["feature_count"],
                    "type_counts": dict(Counter(item["kind"] for item in columns)),
                    "class_support": counts[:64], "features": features,
                    "largest_class_share": profile.get("largest_class_share"),
                    "duplicate_feature_rows": profile.get("duplicate_feature_rows"),
                    "conflicting_feature_groups": profile.get("conflicting_feature_groups"),
                    "groups_per_class_min": min(profile.get("class_groups", {}).values(), default=None),
                    "validation": profile.get("validation"),
                },
                "incumbent": incumbent, "candidates": candidates, "limit": limit,
                "seconds_left": round(seconds_left, 1) if seconds_left is not None else None,
            },
            seconds_left=seconds_left,
        )
        proposed = answer.get("candidates") if answer else None
        if isinstance(proposed, list) and proposed and all(
            isinstance(name, str) and name in candidates for name in proposed
        ):
            plan = list(dict.fromkeys([*proposed, *candidates]))[:limit]
            event = {"agent": "planner", "mode": "llm", "candidates": plan}
            if isinstance(answer.get("reason"), str):
                event["reason"] = answer["reason"][:250]
        else:
            plan = list(candidates)[:limit]
            event = {"agent": "planner", "mode": "rules", "candidates": plan}
        self.events.append(event)
        return plan

    def review(
        self, scores: list[dict], candidates: dict, seconds_left: float, *,
        rule_choice: str | None = None,
    ) -> str | None:
        answer = self._ask(
            "reviewer",
            'Review development CV only. Consider macro-F1, fold variation, rare class recall, and '
            'recorded runtime. Return {"candidate":"candidate_id","reason":"short hypothesis"} for '
            'one untried configuration worth testing, or {"candidate":null,"reason":"why stop"}.',
            {"cv_scores": scores, "candidates": candidates, "seconds_left": round(seconds_left, 1)},
            seconds_left=seconds_left,
        )
        if answer is not None and "candidate" in answer:
            choice = answer["candidate"]
            if choice is None or isinstance(choice, str) and choice in candidates:
                event = {"agent": "reviewer", "mode": "llm", "candidate": choice}
                if isinstance(answer.get("reason"), str):
                    event["reason"] = answer["reason"][:250]
                self.events.append(event)
                return choice
        choice = rule_choice if scores else next(iter(candidates), None)
        self.events.append({"agent": "reviewer", "mode": "rules", "candidate": choice})
        return choice
