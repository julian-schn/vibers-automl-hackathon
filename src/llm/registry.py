"""Per-agent LLM lookup from configs/agents.yaml. Returns None -> deterministic fallback."""

from __future__ import annotations

import os
from typing import Any

from src.config import get_settings, load_yaml
from src.llm.client import OpenAICompatClient

# no "profiler": Phase 2 is a script without LLM (docs/pipeline.md)
AGENTS = ["requirements", "feature", "experimenter", "validator", "translator", "run_summary", "model_card"]
# old agent names still read from configs/agents.local.yaml overrides (issue #9: business -> requirements)
ALIASES = {"business": "requirements"}


def canonical(agent: str) -> str:
    return ALIASES.get(agent, agent)


def _merged() -> dict[str, Any]:
    """configs/agents.yaml, overlaid by the gitignored configs/agents.local.yaml if present."""
    path = get_settings().agents_config
    cfg = load_yaml(path)
    local = path.with_name("agents.local.yaml")
    if local.exists():
        loc = load_yaml(local)
        cfg["defaults"] = {**(cfg.get("defaults") or {}), **(loc.get("defaults") or {})}
        agents = dict(cfg.get("agents") or {})
        for name, over in (loc.get("agents") or {}).items():
            agents[name] = {**(agents.get(name) or {}), **(over or {})}
        cfg["agents"] = agents
    return cfg


def agent_config(agent: str) -> dict[str, Any]:
    agent = canonical(agent)
    cfg = _merged()
    agents = cfg.get("agents") or {}
    override: dict[str, Any] = {}
    for old, new in ALIASES.items():  # an override under the old name applies, the new name wins
        if new == agent:
            override.update(agents.get(old) or {})
    override.update(agents.get(agent) or {})
    return {**(cfg.get("defaults") or {}), **override}


def get_llm(agent: str) -> OpenAICompatClient | None:
    agent = canonical(agent)
    if os.environ.get("AUTOML_NO_LLM"):
        return None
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
        timeout_s=cfg.get("timeout_s", 60), reasoning_effort=cfg.get("reasoning_effort"),
        max_retries=cfg.get("max_retries", 1),
    )


def describe_agents() -> list[dict[str, Any]]:
    """Public view for GET /agents (no secrets)."""
    out = []
    for name in AGENTS:
        cfg = agent_config(name)
        key_env = cfg.get("api_key_env")
        live = not os.environ.get("AUTOML_NO_LLM") and cfg.get("enabled", True) and (not key_env or bool(os.environ.get(key_env)))
        out.append({"agent": name, "base_url": cfg.get("base_url"), "model": cfg.get("model"),
                    "api_key_env": key_env, "mode": "llm" if live else "fallback"})
    return out
