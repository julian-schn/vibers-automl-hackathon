"""OpenRouter requests guarded by the API key's project credit limit."""

from __future__ import annotations

import json
import os
import time
from decimal import Decimal, InvalidOperation
from urllib.request import Request, urlopen

API_URL = "https://openrouter.ai/api/v1"
API_URLS = frozenset({API_URL, "https://eu.openrouter.ai/api/v1", "https://us.openrouter.ai/api/v1"})
DEFAULT_MODEL = "google/gemini-2.5-flash-lite"
MAX_REQUEST_BYTES = 10_240
MAX_COMPLETION_TOKENS = 320
# Leave headroom for provider tokenization and billing near the key limit.
MIN_REMAINING_USD = Decimal("0.02")


class BudgetError(ValueError):
    """The budget could not be verified or cannot cover another request."""


def usd_amount(value: object) -> Decimal | None:
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def configured_budget() -> Decimal | None:
    return usd_amount(os.getenv("OPENROUTER_BUDGET_USD"))


def prepare_request(payload: dict, timeout: float, endpoint: str = API_URL) -> tuple[Request, float, dict]:
    """Check the provider's limit using the inference key before dispatching a paid call."""
    deadline = time.perf_counter() + timeout
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise BudgetError("openrouter_missing_api_key")
    budget = configured_budget()
    if not budget:
        raise BudgetError("openrouter_missing_usd_budget")
    if endpoint not in API_URLS:
        raise BudgetError("openrouter_unsupported_endpoint")

    payload = {
        **payload,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "provider": {
            "sort": "price",
            "require_parameters": True,
            "allow_fallbacks": False,
            "max_price": {"prompt": 0.50, "completion": 2.00, "request": 0},
        },
    }
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_REQUEST_BYTES:
        raise BudgetError("openrouter_input_too_large")

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        with urlopen(Request(f"{endpoint}/key", headers=headers), timeout=min(5.0, timeout)) as response:
            metadata = json.load(response)["data"]
        limit = usd_amount(metadata.get("limit"))
        remaining = usd_amount(metadata.get("limit_remaining"))
        reset = metadata.get("limit_reset")
        management = metadata.get("is_management_key", False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise BudgetError("openrouter_budget_check_failed") from error

    if management or limit is None or limit > budget or reset is not None:
        raise BudgetError("openrouter_project_key_limit_required")
    if remaining is None or min(limit, remaining) < MIN_REMAINING_USD:
        raise BudgetError("openrouter_budget_exhausted")

    seconds_left = deadline - time.perf_counter()
    if seconds_left <= 0:
        raise BudgetError("openrouter_budget_check_timeout")
    request = Request(f"{endpoint}/chat/completions", data=body, headers=headers)
    return request, seconds_left, {
        "key_limit_usd": float(limit), "key_remaining_usd": float(remaining),
    }
