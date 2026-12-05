"""Phase 6 steps 2, 4, 5: render ``templates/project`` into a runnable project for one model.

``package_run(run_dir, model_id, sample)`` writes ``<run_dir>/project/`` and ``<run_dir>/project.zip``:
predict CLI, pinned requirements (only what inference needs), the model, ``schema.py``,
``model_card.md`` if present, fixed tests with a sample from the run, and exactly the ``src``
modules the pickled pipeline imports (found from the pickle, then their ``src.*`` imports).
"""

from __future__ import annotations

import ast
import importlib.metadata as md
import io
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src import store
from src.config import ROOT

TEMPLATE = ROOT / "templates" / "project"
RENDERED = {".py", ".md", ".txt"}
SAMPLE_ROWS = 25
ALWAYS = ["numpy", "pandas", "joblib", "pytest"]      # predict.py + tests
DIST = {"sklearn": "scikit-learn", "yaml": "pyyaml"}   # import name -> distribution name


class _Scan(pickle.Unpickler):
    """Collect the module of every class a pickle references, without keeping the object."""

    def __init__(self, f):
        super().__init__(f)
        self.modules: set[str] = set()

    def find_class(self, module, name):
        self.modules.add(module)
        return super().find_class(module, name)


def pickled_modules(model: Any) -> set[str]:
    buf = io.BytesIO()
    pickle.dump(model, buf)
    buf.seek(0)
    scan = _Scan(buf)
    scan.load()
    return scan.modules


def _module_file(name: str) -> Path | None:
    base = ROOT / Path(*name.split("."))
    if base.with_suffix(".py").exists():
        return base.with_suffix(".py")
    if (base / "__init__.py").exists():
        return base / "__init__.py"
    return None


def _imports(path: Path) -> set[str]:
    """Top-level and ``src.*`` module names imported by a source file."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
            if node.module.startswith("src"):  # `from src.features import generators` imports a module
                out |= {f"{node.module}.{a.name}" for a in node.names if _module_file(f"{node.module}.{a.name}")}
    return out


def src_closure(start: set[str]) -> tuple[set[Path], set[str]]:
    """Files of the ``src`` modules reachable from ``start`` and the third-party packages they import."""
    todo = [m for m in start if m == "src" or m.startswith("src.")]
    files: set[Path] = set()
    third: set[str] = {m.split(".")[0] for m in start if not m.startswith("src")}
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        parts = name.split(".")
        for i in range(1, len(parts) + 1):  # every parent package needs its __init__.py
            f = _module_file(".".join(parts[:i]))
            if f is not None:
                files.add(f)
        f = _module_file(name)
        if f is None:
            continue
        for imp in _imports(f):
            if imp == "src" or imp.startswith("src."):
                todo.append(imp)
            else:
                third.add(imp.split(".")[0])
    return files, third


def requirements(packages: set[str]) -> list[str]:
    """Pinned lines for third-party packages, using the versions installed here."""
    lines = []
    for pkg in sorted(packages):
        if pkg in sys.stdlib_module_names or pkg.startswith("_") or pkg == "__future__":
            continue
        dist = DIST.get(pkg, pkg)
        try:
            lines.append(f"{dist}=={md.version(dist)}")
        except md.PackageNotFoundError:
            continue
    return lines


def _render(text: str, values: dict[str, str]) -> str:
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def package_run(run_dir: Path, model_id: str, sample: pd.DataFrame | None = None) -> Path:
    """Build ``run_dir/project`` and ``run_dir/project.zip``; returns the zip path."""
    mdir = store.model_dir(model_id)
    meta = store.read_json(mdir / "meta.json")
    model = joblib.load(mdir / "model.joblib")
    proj = run_dir / "project"
    shutil.rmtree(proj, ignore_errors=True)
    proj.mkdir(parents=True)

    m = meta.get("metrics") or {}
    values = {
        "run_id": meta.get("run_id") or "-", "target": meta["target"], "id_column": meta.get("id_column") or "row_id",
        "model_name": meta.get("model_name") or "-", "n_classes": str(len(meta.get("classes", []))),
        "n_inputs": str(len(meta.get("input_columns", []))), "created_at": str(meta.get("created_at", ""))[:10],
        "trained_rows": f"{meta['trained_rows']:,}" if meta.get("trained_rows") else "all labelled",
        "macro_f1": f"{m['macro_f1']:.4f}" if "macro_f1" in m else "-",
        "balanced_accuracy": f"{m['balanced_accuracy']:.4f}" if "balanced_accuracy" in m else "-",
    }
    for f in TEMPLATE.rglob("*"):
        if f.is_dir() or "__pycache__" in f.parts:
            continue
        dest = proj / f.relative_to(TEMPLATE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in RENDERED:
            dest.write_text(_render(f.read_text(), values))
        else:
            shutil.copy(f, dest)

    (proj / "model").mkdir()
    shutil.copy(mdir / "model.joblib", proj / "model" / "model.joblib")
    shutil.copy(mdir / "meta.json", proj / "model" / "meta.json")
    third = set(ALWAYS)
    for name in ("schema.py", "model_card.md"):
        if (run_dir / name).exists():
            shutil.copy(run_dir / name, proj / name)
    if (proj / "schema.py").exists():
        third.add("pandera")

    files, deps = src_closure(pickled_modules(model))
    for f in sorted(files):
        dest = proj / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest)
    (proj / "requirements.txt").write_text("\n".join(requirements(third | deps)) + "\n")

    if sample is not None and len(sample):
        sample = sample.head(SAMPLE_ROWS)
        sample.to_csv(proj / "tests" / "sample_input.csv", index=False)
        from src.predict import predict_frame
        predict_frame(model_id, sample).to_csv(proj / "tests" / "sample_expected.csv", index=False)
    else:  # no sample: the data-driven tests skip themselves
        for t in (proj / "tests").glob("test_*.py"):
            t.unlink()

    zip_path = shutil.make_archive(str(run_dir / "project"), "zip", proj)
    return Path(zip_path)
