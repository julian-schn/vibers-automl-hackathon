"""Per-agent LLM lookup from configs/agents.yaml. Returns None -> deterministic fallback."""

from __future__ import annotations

import os
from typing import Any

from src.config import get_settings, load_yaml
from src.llm.client import OpenAICompatClient

AGENTS = ["business", "profiler", "feature", "experimenter", "validator", "translator"]


def agent_config(agent: str) -> dict[str, Any]:
    cfg = load_yaml(get_settings().agents_config)
    override = (cfg.get("agents") or {}).get(agent) or {}
    return {**(cfg.get("defaults") or {}), **override}


def get_llm(agent: str) -> OpenAICompatClient | None:
    cfg = agent_config(agent)
    if not cfg.get("enabled", True):
        return None
    key_env = cfg.get("api_key_env")
    api_key = os.environ.get(key_env) if key_env else None
    if key_env and not api_key:
        return None
    return OpenAICompatClient(
        agent=agent, base_url=cfg["base_url"], model=cfg["model"], api_key=api_key,
        temperature=cfg.get("temperature", 0.0), max_tokens=cfg.get("max_tokens", 1500),
        timeout_s=cfg.get("timeout_s", 60),
    )


def describe_agents() -> list[dict[str, Any]]:
    """Public view for GET /agents (no secrets)."""
    out = []
    for name in AGENTS:
        cfg = agent_config(name)
        key_env = cfg.get("api_key_env")
        live = cfg.get("enabled", True) and (not key_env or bool(os.environ.get(key_env)))
        out.append({"agent": name, "base_url": cfg.get("base_url"), "model": cfg.get("model"),
                    "api_key_env": key_env, "mode": "llm" if live else "fallback"})
    return out
