"""One command, deterministic, no LLM: train.csv -> model + submission.csv.

    python run_pipeline.py                 # full preset
    python run_pipeline.py --preset quick  # ~45 s smoke run
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import time
from pathlib import Path

from src import store
from src.orchestrator import Orchestrator, create_run
from src.schemas.run import RunCreate

ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "train.csv")
    ap.add_argument("--test", type=Path, default=ROOT / "data" / "test_features.csv")
    ap.add_argument("--prompt", default="Predict the contact for every row.")
    ap.add_argument("--preset", choices=["quick", "full"], default="full")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "submission.csv")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for k in [k for k in os.environ if k.endswith("_API_KEY")]:
        os.environ.pop(k)  # deterministic: agents use their rule-based fallbacks

    t0 = time.perf_counter()
    tr = store.save_dataset(a.train.read_bytes(), a.train.name)
    te = store.save_dataset(a.test.read_bytes(), a.test.name)
    run = create_run(RunCreate(dataset_id=tr["dataset_id"], test_dataset_id=te["dataset_id"],
                               prompt=a.prompt, budget_preset=a.preset, auto_approve=True))
    run = Orchestrator(run.id).advance()
    for ev in store.read_events(run.id):
        print(f"[{ev.phase or '-':<24}] {ev.message}")
    if run.status != "completed":
        print(f"FAILED: {run.error}")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(store.run_dir(run.id) / "submission.csv", a.out)
    print(f"\nrun={run.id} model={run.model_id} metrics={run.best_metrics}")
    print(f"submission -> {a.out}  ({time.perf_counter() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
