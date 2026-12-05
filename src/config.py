"""Settings: env vars (prefix AUTOML_) override configs/base.yaml."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# Provider keys (OPENROUTER_API_KEY, ...) may live in a gitignored .env; real env vars win.
load_dotenv(ROOT / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTOML_", env_file=".env", extra="ignore")

    seed: int = 42
    outputs_dir: Path = ROOT / "outputs"
    base_config: Path = ROOT / "configs" / "base.yaml"
    agents_config: Path = ROOT / "configs" / "agents.yaml"
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    def preset(self, name: str) -> dict[str, Any]:
        return load_yaml(self.base_config)["presets"][name]


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache
def get_settings() -> Settings:
    return Settings()
