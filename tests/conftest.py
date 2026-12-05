import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def tiny_df() -> pd.DataFrame:
    """Synthetic data shaped like the real task: ids, groups, dates, missingness, 3 classes."""
    rng = np.random.default_rng(42)
    n = 600
    label = rng.choice(["A", "B", "C"], size=n, p=[0.6, 0.3, 0.1])
    start = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    lead = np.where(label == "A", 10, np.where(label == "B", 40, 90)) + rng.integers(0, 5, n)
    df = pd.DataFrame({
        "row_id": [f"TR_{i:06d}" for i in range(n)],
        "flag": (label == "C").astype(int),
        "category": rng.choice(["X", "Y", "Z"], size=n),
        "batch_wave": [f"W{i // 10:03d}" for i in range(n)],
        "qty": rng.normal(100, 10, n).round(1),
        "constant": "K",
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": (start + pd.to_timedelta(lead, unit="D")).strftime("%Y-%m-%d"),
        "optional_code": np.where(label == "B", None, "OPT"),
        "label": label,
    })
    return df


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    from src.config import get_settings
    get_settings.cache_clear()
    monkeypatch.setenv("AUTOML_OUTPUTS_DIR", str(tmp_path))
    # isolate from a developer's configs/agents.local.yaml (e.g. a local Ollama model)
    import shutil
    from src.config import ROOT
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    shutil.copy(ROOT / "configs" / "agents.yaml", cfg_dir / "agents.yaml")
    monkeypatch.setenv("AUTOML_AGENTS_CONFIG", str(cfg_dir / "agents.yaml"))
    for k in ("OPENAI_API_KEY",):
        monkeypatch.delenv(k, raising=False)
    yield tmp_path
    get_settings.cache_clear()
