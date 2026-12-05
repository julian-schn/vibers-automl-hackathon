"""Phase state machine (CRISP-DM). Pauses at human gates G1/G2; G3-G5 are checked automatically.

Each call to ``advance(run_id)`` continues from the first phase whose gate has not passed,
so a run can stop for approval and be resumed by a later job.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import store
from src.agents.base import AgentContext
from src.agents.requirements import propose_task_spec, read_docs
from src.agents.experimenter import run_experiments, tune_and_select
from src.agents.feature import plan_features
from src.agents.profiler import run_profiler
from src.agents.validator import validate, validate_submission
from src.config import ROOT, get_settings
from src.llm.client import TokenMeter
from src.evaluation.decision import decide_go, log_decision, success_criteria
from src.evaluation.leakage_audit import audit_leakage
from src.evaluation.score import confusion, score
from src.models.catalog import DEFAULT_MODEL
from src.models.ensemble import MeanEnsemble
from src.models.portfolio import build_estimator
from src.models.train_cv import build_model, fit_full, train_cv
from src.models.weights import predict_labels, weight_vector, weighted_argmax
from src.features.checks import leakage_checks
from src.features.transforms import TabularFeatures
from src.pipeline.folds import make_folds
from src.pipeline.llm_view import profile_for_llm
from src.pipeline.profile import stratified_sample
from src.pipeline.schema import write_schema
from src.schemas.experiment import CVReport
from src.schemas.profile import CVStrategy, Profile
from src.schemas.run import Gate, GateStatus, Phase, Run, RunCreate, RunStatus
from src.schemas.task_spec import TaskSpec

log = logging.getLogger(__name__)

DEFAULT_DOCS = ["README.md", "docs/problem_brief.md", "docs/data_dictionary.md"]

GATES = [
    ("G1", "task_spec confirmed", True, Phase.bu),
    ("G2", "profile + CV strategy confirmed", True, Phase.du),
    ("G3", "features built inside CV folds, target excluded", False, Phase.dp),
    ("G4", "CV Macro-F1 ≥ DecisionTree baseline on same folds", False, Phase.mod),
    ("G5", "validator checks green", False, Phase.eval),
]


def create_run(req: RunCreate) -> Run:
    store.dataset_meta(req.dataset_id)  # raises if missing
    if req.test_dataset_id:
        store.dataset_meta(req.test_dataset_id)
    run = Run(
        id=store.new_id("run"), dataset_id=req.dataset_id, test_dataset_id=req.test_dataset_id,
        prompt=req.prompt, budget_preset=req.budget_preset, auto_approve=req.auto_approve,
        gates=[Gate(id=g, label=label, human=human) for g, label, human, _ in GATES],
        created_at=store.now(), updated_at=store.now(),
    )
    store.save_run(run)
    docs = req.docs if req.docs is not None else read_docs([ROOT / p for p in DEFAULT_DOCS])
    store.write_json(store.run_dir(run.id) / "docs.json", docs)
    return run


def decide_gate(run_id: str, gate_id: str, approved: bool, comment: str | None) -> Run:
    run = store.load_run(run_id)
    gate = _gate(run, gate_id)
    if gate.status != GateStatus.awaiting_approval:
        raise ValueError(f"{gate_id} is not awaiting approval (status={gate.status})")
    if approved:
        gate.status, gate.reason = GateStatus.passed, comment
        store.append_event(run_id, type="gate_passed", phase=run.phase, message=f"{gate_id} approved",
                           data={"gate": gate_id, "comment": comment})
    else:
        # rejected -> redo that phase (user may have edited task_spec via PUT first)
        gate.status, gate.reason = GateStatus.pending, comment
        if gate_id == "G1" and comment:
            run.prompt = f"{run.prompt}\n\nUser correction: {comment}"
        store.append_event(run_id, type="gate_failed", phase=run.phase, message=f"{gate_id} rejected, redoing phase",
                           data={"gate": gate_id, "comment": comment})
    run.status = RunStatus.queued
    store.save_run(run)
    return run


class Orchestrator:
    def __init__(self, run_id: str):
        self.run = store.load_run(run_id)
        self.dir = store.run_dir(run_id)
        self.settings = get_settings()
        self.preset = self.settings.preset(self.run.budget_preset)
        self.ctx = AgentContext(emit=self._step, on_decision=self._decision, seed=self.settings.seed,
                                meter=TokenMeter(self.run.tokens_by_phase), elapsed=self._elapsed)
        self._phase_t0: float | None = None
        self._time_hit = False
        self._apply_budget()

    # ---------- plumbing ----------
    def _emit(self, type_: str, message: str, data: dict[str, Any] | None = None) -> None:
        store.append_event(self.run.id, type=type_, phase=self.run.phase, message=message, data=data or {})

    def _step(self, message: str, data: dict) -> None:
        self._emit("step", message, data)

    def _decision(self, d) -> None:
        self._emit("decision", f"{d.agent}: {d.title} → {d.decision}", d.model_dump())

    # ---------- budget ----------
    def _apply_budget(self) -> None:
        """Hard limits from task_spec.budget; before Phase 1 has written it, from the preset."""
        spec_path = self.dir / "task_spec.yaml"
        if spec_path.exists():
            b = TaskSpec.model_validate(store.read_yaml(spec_path)).budget
            minutes, tokens = b.max_minutes, b.max_tokens
        else:
            minutes, tokens = self.preset.get("max_minutes"), self.preset.get("max_tokens")
        self.ctx.max_seconds = None if minutes is None else float(minutes) * 60
        self.ctx.max_tokens = None if tokens is None else int(tokens)

    def _elapsed(self) -> float:
        """Compute seconds of this run: finished phases + the running one (gate waits excluded)."""
        running = time.perf_counter() - self._phase_t0 if self._phase_t0 is not None else 0.0
        return sum(self.run.phase_timings.values()) + running

    def _timed(self, phase: Phase, fn):
        self._phase_t0 = time.perf_counter()
        try:
            return fn()
        finally:
            dt = time.perf_counter() - self._phase_t0
            self._phase_t0 = None
            self.run.phase_timings[phase.value] = round(self.run.phase_timings.get(phase.value, 0.0) + dt, 2)

    def _check_time(self, after: Phase) -> None:
        if self._time_hit or not self.ctx.over_time():
            return
        self._time_hit = True
        self.ctx.decide("orchestrator", f"Time budget reached after {after.value}",
                        "skip remaining experiments and optional checks, deploy the best model so far",
                        rationale=[self.ctx.time_note(),
                                   "phases needed for a valid model (preparation, one experiment, checks, deployment) still run"],
                        source="rules")

    def _enter(self, phase: Phase) -> None:
        self.run.phase = phase
        self.ctx.meter.phase = phase.value
        self.run.status = RunStatus.running
        store.save_run(self.run)
        self._emit("phase_started", phase.value)

    def _gate(self, gate_id: str, ok: bool, reason: str, hard: bool = True) -> bool:
        gate = _gate(self.run, gate_id)
        gate.status, gate.reason = (GateStatus.passed if ok else GateStatus.failed), reason
        self._emit("gate_passed" if ok else "gate_failed", f"{gate_id}: {reason}", {"gate": gate_id, "hard": hard})
        store.save_run(self.run)
        if not ok and hard:
            raise RuntimeError(f"{gate_id} failed: {reason}")
        return ok

    def _await(self, gate_id: str, data: dict[str, Any]) -> bool:
        """Return True if the run must pause for the user."""
        gate = _gate(self.run, gate_id)
        if self.run.auto_approve:
            gate.status, gate.reason = GateStatus.passed, "auto_approve"
            self._emit("gate_passed", f"{gate_id} auto-approved", {"gate": gate_id})
            store.save_run(self.run)
            return False
        gate.status = GateStatus.awaiting_approval
        self.run.status = RunStatus.awaiting_approval
        store.save_run(self.run)
        self._emit("gate_pending", f"{gate_id}: waiting for user approval", {"gate": gate_id, **data})
        return True

    def _passed(self, gate_id: str) -> bool:
        return _gate(self.run, gate_id).status == GateStatus.passed

    # ---------- driver ----------
    def advance(self) -> Run:
        try:
            rolled_back = True
            while rolled_back:  # a No-Go resets gates from the rollback phase on (at most once, see evaluation)
                rolled_back = False
                for gate_id, phase, phase_fn in [("G1", Phase.bu, self.business),
                                                 ("G2", Phase.du, self.data_understanding),
                                                 ("G3", Phase.dp, self.data_preparation),
                                                 ("G4", Phase.mod, self.modeling),
                                                 ("G5", Phase.eval, self.evaluation)]:
                    if self._passed(gate_id) or (gate_id in ("G4", "G5")
                                                 and _gate(self.run, gate_id).status == GateStatus.failed):
                        continue
                    outcome = self._timed(phase, phase_fn)
                    if outcome == "pause":
                        return self.run
                    if outcome == "rollback":
                        rolled_back = True
                        break
                    self._check_time(phase)
            self._timed(Phase.dep, self.deployment)
        except Exception as e:
            log.exception("run %s failed", self.run.id)
            self.run.status, self.run.error = RunStatus.failed, f"{type(e).__name__}: {e}"
            self._emit("error", self.run.error)
        finally:
            self.run.tokens_by_phase = self.ctx.meter.snapshot()
            self.run.token_usage = dict(self.ctx.meter.usage)
            store.save_run(self.run)
        return self.run

    # ---------- phases ----------
    def business(self):
        self._enter(Phase.bu)
        spec_path = self.dir / "task_spec.yaml"
        if spec_path.exists() and (self.dir / "task_spec.user_edited").exists():
            spec = TaskSpec.model_validate(store.read_yaml(spec_path))  # user edited via PUT
        else:
            columns = list(store.load_dataset(self.run.dataset_id, nrows=0).columns)  # header only for the LLM
            df = store.load_dataset(self.run.dataset_id)  # local rules only (ID detection), never sent
            docs_path = self.dir / "docs.json"
            docs = store.read_json(docs_path) if docs_path.exists() else {}
            spec = propose_task_spec(self.run.prompt, columns, df.nunique().to_dict(), len(df),
                                     self.ctx, preset=self.run.budget_preset, docs=docs)
            spec.budget.max_minutes = float(self.preset.get("max_minutes", spec.budget.max_minutes))
            spec.budget.max_tokens = int(self.preset.get("max_tokens", spec.budget.max_tokens))
            store.write_yaml(spec_path, spec.model_dump(mode="json"))
        self._apply_budget()
        if spec.task_type != "classification":
            raise NotImplementedError("only classification is implemented in this scaffold")
        missing = _g1_missing(spec, list(store.load_dataset(self.run.dataset_id, nrows=0).columns))
        if missing:
            self._gate("G1", False, f"task_spec incomplete: {', '.join(missing)}")
        return "pause" if self._await("G1", {"task_spec": spec.model_dump(mode="json")}) else None

    def data_understanding(self):
        self._enter(Phase.du)
        spec = self.task_spec()
        df = store.load_dataset(self.run.dataset_id)
        if spec.target not in df.columns:
            raise ValueError(f"target '{spec.target}' not in dataset")
        test = store.load_dataset(self.run.test_dataset_id) if self.run.test_dataset_id else None
        profile = run_profiler(df, spec, self.ctx, test=test, max_rows=self.preset.get("sample_rows"),
                               max_memory_mb=self.preset.get("max_memory_mb"))
        store.write_json(self.dir / "profile.json", profile.model_dump(mode="json"))
        llm_view = profile_for_llm(profile)
        store.write_json(self.dir / "profile_llm.json", llm_view)
        write_schema(self.dir / "schema.py", df, profile, test=test, run_id=self.run.id)
        self._step("Wrote profile.json, profile_llm.json and schema.py",
                   {"llm_view_tokens": llm_view["token_estimate"],
                    "llm_view_columns": len(llm_view["columns"]["rows"])})
        summary = {"cv_strategy": profile.cv_strategy.model_dump(), "drop": profile.drop,
                   "scope": profile.scope.model_dump() if profile.scope else None,
                   "n_classes": profile.target.n_classes, "imbalance_ratio": profile.target.imbalance_ratio}
        return "pause" if self._await("G2", summary) else None

    def data_preparation(self):
        self._enter(Phase.dp)
        spec, profile = self.task_spec(), self.profile()
        scope = profile.scope
        rows = scope.rows_used if scope and scope.sampled else None
        df = stratified_sample(_labelled(store.load_dataset(self.run.dataset_id), spec.target), spec.target,
                               rows, self.settings.seed)
        df.to_csv(self.dir / "train_sample.csv", index=False) if rows else None
        cv = profile.cv_strategy
        groups = df[cv.group_column] if cv.group_column else None
        folds = make_folds(df[spec.target].astype(str), cv, groups, self.preset["n_splits"], self.settings.seed)
        ids = df[spec.id_column] if spec.id_column else pd.Series(range(len(df)))
        store.write_json(self.dir / "folds.json", dict(zip(ids.astype(str), folds.tolist())))
        X, y = self._X(df, spec), df[spec.target].astype(str)
        ablation: list[dict] = []
        plan = plan_features(profile, self.ctx, spec=spec, X=X, y=y, folds=folds, ablation_out=ablation)
        rb = self.dir / "rollback.json"  # leakage No-Go (#31): drop the columns the audit flagged
        if rb.exists() and (extra := store.read_json(rb).get("drop_features")):
            plan["drop"] = sorted(set(plan["drop"]) | set(extra))
            self.ctx.decide("feature", "Rollback: drop leaking columns", ", ".join(extra),
                            rationale=["the validator's leakage audit flagged them (leakage_audit.json)"])
        store.write_json(self.dir / "feature_plan.json", plan)
        n_features = self._write_feature_artifacts(X, plan, ablation)
        checks = leakage_checks(X, y, folds, plan)
        self._step("leakage checks", checks)
        failed = [k for k, v in checks.items() if not v]
        self._gate("G3", not failed,
                   f"{X.shape[1]} raw -> {n_features} features, {len(set(folds))} folds ({cv.kind})"
                   + (f"; failed: {', '.join(failed)}" if failed else "; leakage checks passed"))

    def _write_feature_artifacts(self, X: pd.DataFrame, plan: dict[str, Any], ablation: list[dict]) -> int:
        """pipeline.yaml (unfitted recipe) and feature_set.json (feature, origin, ablation), Phase 3 outputs."""
        store.write_yaml(self.dir / "pipeline.yaml", {
            "variant": "tree",
            "steps": [{"name": "features", "class": "src.features.transforms.TabularFeatures", "params": plan},
                      {"name": "model", "class": "chosen in modeling (phase 4)"}],
            "fit": "without target: once; learned parts (categories, pairs, frequencies): inside each CV fold",
        })
        t = TabularFeatures(**plan).fit(X)  # target-free fit, only to list the features it produces
        by_name = {r["name"]: r for r in ablation}
        store.write_json(self.dir / "feature_set.json", {
            "note": "features as produced on all training rows; pairs and frequencies are re-learned per fold",
            "features": [{"feature": f, "origin": o,
                          "ablation": {k: by_name[f][k] for k in ("base_macro_f1", "macro_f1", "delta")}
                          if f in by_name else None}
                         for f, o in t.feature_origins().items()],
            "discarded": [r for r in ablation if r["op"] not in plan.get("extra", [])],
        })
        return len(t.feature_names_out_)

    def modeling(self):
        self._enter(Phase.mod)
        spec = self.task_spec()
        df, folds = self._train_frame(spec)
        X, y = self._X(df, spec), df[spec.target].astype(str)
        plan = store.read_json(self.dir / "feature_plan.json")

        exp_path = self.dir / "experiments.jsonl"
        exp_path.unlink(missing_ok=True)

        def on_exp(exp):
            with open(exp_path, "a") as f:
                f.write(exp.model_dump_json() + "\n")
            self._emit("experiment_logged", f"{exp.name}: macro_f1={exp.macro_f1:.4f}", exp.model_dump())

        screening = run_experiments(X, y, folds, plan, self.preset, self.ctx, on_exp,
                                    candidate_models=[m.name for m in spec.candidate_models])
        sel = tune_and_select(X, y, folds, plan, self.preset, self.ctx, screening, on_exp)
        base = screening.baselines["decision_tree"]["metrics"]
        lead = sel.members[0]
        members = [{"model": r.model, "variant": r.variant, "params": r.params, "macro_f1": r.metrics["macro_f1"],
                    "fold_macro_f1": r.fold_macro_f1} for r in sel.members]
        # "model"/"variant"/"params" describe the deployed estimator; an ensemble lists its parts in "members"
        name = "ensemble" if sel.is_ensemble else lead.model
        store.write_json(self.dir / "best_model.json", {
            "model": name, "variant": "+".join(m["variant"] for m in members),
            "params": {} if sel.is_ensemble else lead.params, "features": plan,
            "metrics": sel.metrics, "fold_macro_f1": sel.fold_macro_f1,
            "members": members, "class_weights": sel.class_weights, "selection": sel.history,
            "top": [{"model": r.model, "variant": r.variant, "params": r.params, "macro_f1": r.metrics["macro_f1"]}
                    for r in screening.top],
            "baselines": {k: v["metrics"] for k, v in screening.baselines.items()},
        })
        np.save(self.dir / "oof_proba.npy", sel.oof_proba)  # unweighted; labels = argmax(p · class_weights)
        report = CVReport(
            metrics=sel.metrics, per_class=sel.per_class, labels=sel.classes,
            confusion_matrix=confusion(y, sel.oof_pred, sel.classes), baseline=base,
            robustness=self._robustness(df, X, y, sel),
        )
        store.write_json(self.dir / "cv_report.json", report.model_dump())
        self.run.best_metrics = {k: v for k, v in sel.metrics.items() if k != "rows_evaluated"}
        f1 = sel.metrics["macro_f1"]
        ok = f1 >= base["macro_f1"]  # G4 = best ≥ DecisionTree baseline (Beschluss #16/17)
        self.ctx.decide("orchestrator", "Gate G4: compare against baseline", "pass" if ok else "fail (soft, run continues)",
                        rationale=[f"selected ({name}{', weighted' if sel.weights else ''}) Macro-F1 {f1:.4f} vs "
                                   f"DecisionTree {base['macro_f1']:.4f}, same folds; pass if ≥",
                                   "G4 is soft: a quick run that loses still deploys so the UI has a model, but stays flagged"],
                        source="metrics")
        # soft gate: a quick run that loses to the baseline still deploys, but is flagged
        self._gate("G4", ok, f"macro_f1 {f1:.4f} vs baseline {base['macro_f1']:.4f}", hard=False)

    def _robustness(self, df, X, y, sel) -> dict[str, Any] | None:
        """Re-score the best config on folds grouped by the detected grouping key (AGENTS.md 4)."""
        group = self.profile().cv_strategy.robustness_group_column
        if not group or not self.preset.get("robustness_check") or group not in df.columns:
            return None
        if self.ctx.over_time():
            self.ctx.decide("orchestrator", "Time budget: skip robustness check", f"no grouped re-score on '{group}'",
                            rationale=[self.ctx.time_note(), "the check is optional; the main CV score stays valid"],
                            source="rules")
            return None
        self._step(f"robustness check: best config on folds grouped by {group}", {"group_column": group})
        g_folds = make_folds(y, CVStrategy(kind="stratified_group", group_column=group), df[group],
                             self.preset["n_splits"], self.settings.seed)
        runs = [train_cv(X, y, g_folds, m.params, m.feature_options, seed=self.settings.seed,
                         variant=m.variant, estimator=build_estimator(m.model, m.params)) for m in sel.members]
        proba = np.mean([r.oof_proba for r in runs], axis=0)
        pred = np.array(sel.classes)[weighted_argmax(proba, None if sel.weights is None else np.array(sel.weights))]
        metrics = score(y, pred)["metrics"]
        main, robust = sel.metrics["macro_f1"], metrics["macro_f1"]
        missing = sorted(set(sel.classes) - set(pred))
        self.ctx.decide(
            "orchestrator", "Robustness check on grouped folds", f"Macro-F1 {robust:.4f} (main split {main:.4f})",
            rationale=[f"same config (members, ensemble, weights) re-scored with StratifiedGroupKFold on '{group}', "
                       f"{self.preset['n_splits']} folds",
                       f"drop of {main - robust:.4f}: how much the score relies on groups seen in training",
                       f"classes never predicted when grouped: {', '.join(missing)}" if missing
                       else "every class is still predicted"],
            source="metrics")
        return {"group_column": group, "n_splits": self.preset["n_splits"],
                "metrics": {k: v for k, v in metrics.items() if k != "rows_evaluated"}}

    def evaluation(self):
        self._enter(Phase.eval)
        spec = self.task_spec()
        report = CVReport.model_validate(store.read_json(self.dir / "cv_report.json"))
        df, folds = self._train_frame(spec)
        from src.models.train_cv import CVResult
        best_cfg = store.read_json(self.dir / "best_model.json")
        oof = np.load(self.dir / "oof_proba.npy")
        w = weight_vector(report.labels, best_cfg.get("class_weights"))
        best = CVResult(params=best_cfg["params"], oof_proba=oof,
                        oof_pred=np.array(report.labels)[weighted_argmax(oof, w)],
                        classes=report.labels, metrics=report.metrics, per_class=report.per_class,
                        fold_macro_f1=[], seconds=0)
        checks = validate(best, report.baseline, spec.target, list(self._X(df, spec).columns), self.ctx)
        report.checks = checks
        store.write_json(self.dir / "cv_report.json", report.model_dump())
        return self._go_no_go(spec, df, folds, checks)

    def _go_no_go(self, spec: TaskSpec, df: pd.DataFrame, folds: np.ndarray, checks: dict[str, bool]):
        """Leakage audit + success criterion -> decision.json; G5 = the decision; at most one rollback (#31)."""
        fs_path = self.dir / "feature_set.json"
        audit = audit_leakage(self._X(df, spec), df[spec.target].astype(str), folds,
                              store.read_json(self.dir / "feature_plan.json"),
                              store.read_json(fs_path) if fs_path.exists() else None, self.ctx)
        store.write_json(self.dir / "leakage_audit.json", audit.model_dump(mode="json"))
        cv = store.read_json(self.dir / "cv_report.json")
        criteria = success_criteria(cv, spec, self._elapsed(), self.ctx.meter.total)
        d = decide_go(audit, criteria, checks, self.run.rollbacks, cv)
        store.write_json(self.dir / "decision.json", d.model_dump(mode="json"))
        log_decision(d, self.ctx)
        self._gate("G5", d.verdict == "go", d.reason, hard=False)
        if d.action != "rollback":
            return None  # Go, or No-Go after the one rollback: deploy the best model so far
        self.run.rollbacks += 1
        store.write_json(self.dir / "rollback.json", {"to_phase": d.rollback_phase, "reason": d.reason,
                                                      "drop_features": d.drop_features})
        reset = ["G3", "G4", "G5"] if d.rollback_phase == Phase.dp.value else ["G4", "G5"]
        for g in reset:
            _gate(self.run, g).status, _gate(self.run, g).reason = GateStatus.pending, f"rollback: {d.reason}"
        store.save_run(self.run)
        return "rollback"

    def deployment(self):
        self._enter(Phase.dep)
        spec = self.task_spec()
        best_cfg = store.read_json(self.dir / "best_model.json")
        df, _ = self._train_frame(spec)
        t0 = time.perf_counter()
        name, variant = best_cfg.get("model", DEFAULT_MODEL), best_cfg.get("variant", "tree")
        weights = best_cfg.get("class_weights")
        if len(best_cfg.get("members", [])) > 1:  # top-2 ensemble (#16): refit both, average probabilities
            model = MeanEnsemble([build_model(m["params"], best_cfg["features"], self.settings.seed, m["variant"],
                                              build_estimator(m["model"], m["params"]))
                                  for m in best_cfg["members"]]).fit(self._X(df, spec), df[spec.target].astype(str))
        else:
            # runs from before #15 stored only LightGBM overrides: rebuild those via DEFAULT_PARAMS
            est = build_estimator(name, best_cfg["params"]) if "model" in best_cfg else None
            model = fit_full(self._X(df, spec), df[spec.target], best_cfg["params"], best_cfg["features"],
                             self.settings.seed, variant=variant, estimator=est)
        model_id = store.new_id("mdl")
        mdir = store.model_dir(model_id)
        mdir.mkdir(parents=True)
        joblib.dump(model, mdir / "model.joblib")
        meta = {
            "model_id": model_id, "run_id": self.run.id, "target": spec.target, "id_column": spec.id_column,
            "classes": list(model.classes_), "metrics": best_cfg["metrics"], "params": best_cfg["params"],
            "model_name": name, "variant": variant, "members": best_cfg.get("members", []),
            "class_weights": weights,  # labels = argmax(p · w); probabilities stay unweighted
            "drivers": _drivers(model), "input_columns": list(self._X(df, spec).columns),
            "created_at": store.now().isoformat(), "fit_seconds": round(time.perf_counter() - t0, 1),
        }
        store.write_json(mdir / "meta.json", meta)
        self.run.model_id = model_id
        self._step("model saved", {"model_id": model_id})
        self.ctx.decide("orchestrator", "Deploy the final model", f"refit best config on {len(df):,} rows",
                        rationale=[f"best model: {name} ({variant} variant), params {best_cfg['params']}"
                                   if name != "ensemble" else
                                   f"ensemble: mean of {', '.join(m['model'] for m in best_cfg['members'])}",
                                   "labels use the per-class weight vector (argmax p · w)" if weights
                                   else "labels = argmax of the probabilities (no weight vector)",
                                   "refit on all training rows of this run (CV models are discarded)",
                                   f"most influential inputs: {', '.join(meta['drivers']) or 'n/a for this model'}"],
                        inputs={"model_id": model_id, "fit_seconds": meta["fit_seconds"]}, source="metrics")

        if self.run.test_dataset_id:
            test = store.load_dataset(self.run.test_dataset_id)
            pred = predict_labels(model, test[meta["input_columns"]], weights)
            id_col = spec.id_column or "row_id"
            ids = test[id_col] if id_col in test else pd.Series(range(len(test)), name=id_col)
            sub = pd.DataFrame({id_col: ids, spec.target: pred})
            sub.to_csv(self.dir / "submission.csv", index=False)
            checks = validate_submission(sub, ids, [id_col, spec.target])
            self._step("submission written", checks)
            if not all(checks.values()):
                raise RuntimeError(f"submission invalid: {checks}")

        self.run.status = RunStatus.completed
        self._emit("run_completed", "done", {"model_id": model_id, "metrics": self.run.best_metrics,
                                             "token_usage": dict(self.ctx.meter.usage),
                                             "tokens_by_phase": self.ctx.meter.snapshot(),
                                             "phase_timings": self.run.phase_timings})

    # ---------- helpers ----------
    def task_spec(self) -> TaskSpec:
        return TaskSpec.model_validate(store.read_yaml(self.dir / "task_spec.yaml"))

    def profile(self) -> Profile:
        return Profile.model_validate(store.read_json(self.dir / "profile.json"))

    def _train_frame(self, spec: TaskSpec) -> tuple[pd.DataFrame, np.ndarray]:
        sample = self.dir / "train_sample.csv"
        df = pd.read_csv(sample, low_memory=False) if sample.exists() \
            else _labelled(store.load_dataset(self.run.dataset_id), spec.target)
        fold_map = store.read_json(self.dir / "folds.json")
        ids = df[spec.id_column].astype(str) if spec.id_column else pd.Series(range(len(df))).astype(str)
        return df, ids.map(fold_map).to_numpy(dtype=int)

    @staticmethod
    def _X(df: pd.DataFrame, spec: TaskSpec) -> pd.DataFrame:
        return df.drop(columns=[c for c in (spec.target, spec.id_column) if c and c in df.columns])


def _gate(run: Run, gate_id: str) -> Gate:
    return next(g for g in run.gates if g.id == gate_id)


def _g1_missing(spec: TaskSpec, columns: list[str]) -> list[str]:
    """G1: task_spec complete and schema-valid (target, metric, output, budget, candidates)."""
    missing = []
    if spec.target not in columns:
        missing.append(f"target '{spec.target}' not a column")
    if not spec.metric.primary:
        missing.append("primary metric")
    if not spec.output.columns or spec.target not in spec.output.columns:
        missing.append("output columns")
    if spec.budget.max_minutes <= 0 or spec.budget.max_tokens < 0:
        missing.append("budget")
    if not spec.candidate_models:
        missing.append("candidate models")
    return missing


def _labelled(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Training rows need a label; unlabeled rows are reported by the profiler and skipped."""
    return df[df[target].notna()].reset_index(drop=True)


def _drivers(model, top: int = 5) -> list[str]:
    """Top raw input columns by model importance (derived features map back to their source).

    Tree models: ``feature_importances_``; linear models: mean |coefficient| over classes.
    Models with neither, or names that do not line up, give an empty list instead of an error.
    An ensemble interleaves its members' rankings.
    """
    if hasattr(model, "members_"):
        ranked = [_drivers(m, top) for m in model.members_]
        merged = [c for group in zip(*ranked) for c in group] + [c for r in ranked for c in r]
        return list(dict.fromkeys(merged))[:top]
    est = model.named_steps["model"]
    imp = getattr(est, "feature_importances_", None)
    if imp is None and getattr(est, "coef_", None) is not None:
        imp = np.abs(np.atleast_2d(est.coef_)).mean(0)
    if imp is None:
        return []
    try:
        names = [str(n) for n in model.named_steps["features"].get_feature_names_out()]
    except Exception:
        return []
    if len(names) != len(imp):
        return []
    agg: dict[str, float] = {}
    for n, v in zip(names, imp):
        agg[_raw_column(n)] = agg.get(_raw_column(n), 0) + float(v)
    return sorted(agg, key=agg.get, reverse=True)[:top]


def _raw_column(name: str) -> str:
    """'num__qty' / 'onehot__category_X' / 'num__missingindicator_qty' / 'start__end' -> source column."""
    head, sep, rest = name.partition("__")
    if sep and head in ("num", "onehot", "target"):  # LinearEncoder's ColumnTransformer prefix
        name = rest.removeprefix("missingindicator_")
        if head == "onehot":
            name = name.rsplit("_", 1)[0]
    return name.split("__")[0]
