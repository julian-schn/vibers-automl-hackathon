"""Minimal client for any OpenAI-compatible chat-completions API."""

from __future__ import annotations

import copy
import json
import logging
import re
import threading
from collections import Counter
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class TokenMeter:
    """Thread-safe token counter keyed by phase and agent (feeds run_state.json / cost criterion).

    The orchestrator sets ``phase`` when it enters a phase; ``by_phase`` can be seeded from a
    stored run so a run resumed after a gate keeps counting.
    """

    def __init__(self, by_phase: dict[str, dict[str, dict[str, int]]] | None = None) -> None:
        self._lock = threading.Lock()
        self.phase = "unknown"
        self.by_phase: dict[str, dict[str, dict[str, int]]] = copy.deepcopy(by_phase or {})

    def add(self, agent: str, prompt: int = 0, completion: int = 0) -> None:
        with self._lock:
            slot = self.by_phase.setdefault(self.phase, {}).setdefault(agent, {"prompt": 0, "completion": 0})
            slot["prompt"] += int(prompt)
            slot["completion"] += int(completion)

    @property
    def usage(self) -> Counter[str]:
        """Total tokens per agent over all phases."""
        with self._lock:
            out: Counter[str] = Counter()
            for agents in self.by_phase.values():
                for agent, t in agents.items():
                    out[agent] += t["prompt"] + t["completion"]
            return out

    @property
    def total(self) -> int:
        return sum(self.usage.values())

    def snapshot(self) -> dict[str, dict[str, dict[str, int]]]:
        with self._lock:
            return copy.deepcopy(self.by_phase)


class OpenAICompatClient:
    def __init__(self, agent: str, base_url: str, model: str, api_key: str | None,
                 temperature: float = 0.0, max_tokens: int = 1500, timeout_s: float = 60,
                 reasoning_effort: str | None = None, max_retries: int = 1):
        self.agent = agent
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        # reasoning models (qwen3.x, deepseek-r1, o-series) can spend the whole budget thinking;
        # "none" turns that off where the provider supports it (Ollama, OpenAI)
        self.reasoning_effort = reasoning_effort
        self.transcript: list[dict] = []  # every exchange, for the run's decision log
        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=timeout_s, max_retries=max_retries)

    def chat(self, system: str, user: str, meter: TokenMeter | None = None, json_mode: bool = False) -> str:
        kwargs: dict = {"response_format": {"type": "json_object"}} if json_mode else {}
        if self.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        resp = self._client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        if meter is not None and resp.usage:
            meter.add(self.agent, resp.usage.prompt_tokens or 0, resp.usage.completion_tokens or 0)
        text = resp.choices[0].message.content or ""
        self.transcript.append({"model": self.model, "system": _clip(system), "user": _clip(user),
                                "response": _clip(text), "tokens": resp.usage.total_tokens if resp.usage else None})
        return text

    def chat_json(self, system: str, user: str, schema: type[T], meter: TokenMeter | None = None) -> T:
        """Ask for JSON matching ``schema``; one repair attempt on validation failure."""
        sys_prompt = (f"{system}\n\nReply with a single JSON object matching this JSON schema, nothing else:\n"
                      f"{json.dumps(schema.model_json_schema())}")
        text = self.chat(sys_prompt, user, meter, json_mode=True)
        for attempt in range(2):
            try:
                return schema.model_validate_json(_strip_fences(text))
            except ValidationError as e:
                if attempt == 1:
                    raise LLMError(f"{self.agent}: invalid JSON from model: {e}") from e
                text = self.chat(sys_prompt, f"{user}\n\nYour previous reply was invalid:\n{e}\nReturn corrected JSON.",
                                 meter, json_mode=True)
        raise AssertionError("unreachable")


def _clip(text: str, n: int = 4000) -> str:
    return text if len(text) <= n else f"{text[:n]}… [{len(text) - n} chars truncated]"


def _strip_fences(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models (qwen, deepseek)
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    return t.strip()
