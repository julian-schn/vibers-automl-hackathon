// AutoML Runs frontend: hash router + three views (home, new run, run detail).

import { api } from "./api.js";
import { barChart, confusionHeatmap } from "./charts.js";
import { comparisonBars, detailTable, metric, modelName, plainResults, previewTable, qualitySummary, referenceExperiment, scoredModels, seconds } from "./dashboard.js";
import { clear, downloadBlob, fmt, h, table, toast } from "./dom.js";
import { getLang, onLangChange, setLang, t, translateStatic } from "./i18n.js";
import { exportJson, exportXml } from "./sessionlog.js";

const PHASES = [
  ["business_understanding", () => t("phase.business_understanding")],
  ["data_understanding", () => t("phase.data_understanding")],
  ["data_preparation", () => t("phase.data_preparation")],
  ["modeling", () => t("phase.modeling")],
  ["evaluation", () => t("phase.evaluation")],
  ["deployment", () => t("phase.deployment")],
];
const STATUS = {
  queued: ["info", "◷", () => t("status.queued")],
  running: ["info", "▶", () => t("status.running")],
  awaiting_approval: ["warn", "!", () => t("status.awaiting_approval")],
  completed: ["good", "✓", () => t("status.completed")],
  failed: ["bad", "✕", () => t("status.failed")],
};
const GATE = {
  pending: ["", "○", () => t("gate.pending")],
  awaiting_approval: ["warn", "!", () => t("gate.awaiting_approval")],
  passed: ["good", "✓", () => t("gate.passed")],
  failed: ["bad", "✕", () => t("gate.failed")],
};
const METRICS = ["macro_f1", "balanced_accuracy", "weighted_f1", "accuracy"];
const METRIC_LABEL = { macro_f1: "Macro-F1", balanced_accuracy: "Balanced accuracy", weighted_f1: "Weighted-F1", accuracy: "Accuracy" };

const view = document.getElementById("view");
let current = null; // active run controller, disposed on navigation

// ---------- shared bits ----------
function badge(kind, icon, text) {
  return h("span", { class: `badge ${kind}` }, h("span", { "aria-hidden": "true" }, icon), text);
}
const statusBadge = (st) => {
  const [kind, icon, label] = STATUS[st] || ["", "?", () => st];
  return badge(kind, icon, label());
};

function card(title, ...children) {
  const id = `h-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
  return h("section", { class: "card", "aria-labelledby": id }, h("h2", { id }, title), ...children);
}

function errorText(e) { return e?.message || String(e); }

async function guard(btn, fn) {
  btn.disabled = true;
  try { await fn(); } catch (e) { toast(errorText(e), "error"); } finally { btn.disabled = false; }
}

// ---------- sidebar ----------
async function renderSidebar(activeId) {
  const list = document.getElementById("run-list");
  try {
    const runs = await api.runs();
    clear(list);
    if (!runs.length) list.append(h("li", { class: "empty small" }, t("sidebar.empty")));
    for (const r of runs) {
      list.append(h("li", {}, h("a", { href: `#/runs/${r.id}`, "aria-current": r.id === activeId ? "page" : null },
        h("span", { class: "run-title" }, r.prompt.split("\n")[0] || r.id),
        h("span", { class: "row small" }, statusBadge(r.status), h("span", { class: "muted" }, fmt.time(r.created_at))),
      )));
    }
  } catch (e) {
    clear(list).append(h("li", { class: "small" }, t("sidebar.unreachable", { error: errorText(e) })));
  }
}

async function renderAgents() {
  const list = document.getElementById("agent-list");
  try {
    const agents = await api.agents();
    // read-only status: which agents call an LLM and which use their rule-based fallback
    clear(list).append(...agents.map((a) => h("li", {},
      h("span", {}, a.agent),
      h("span", { class: a.mode === "llm" ? "agent-mode llm" : "agent-mode" },
        a.mode === "llm" ? `LLM · ${a.model}` : t("sidebar.rule_based")))));
  } catch { /* sidebar is optional */ }
}

// ---------- home ----------
function homeView() {
  view.append(h("section", { class: "hero home-hero" },
    h("h1", { tabindex: "-1" }, t("home.title")),
    h("p", {}, t("home.lead")),
    h("a", { class: "button", href: "#/new" }, t("home.start"))),
    h("div", { class: "home-steps" },
      card(t("home.data_title"), h("p", {}, t("home.data_body"))),
      card(t("home.goal_title"), h("p", {}, t("home.goal_body"))),
      card(t("home.results_title"), h("p", {}, t("home.results_body")))));
}

// ---------- new run ----------
async function newRunView() {
  const datasets = await api.datasets().catch(() => []);
  const options = (sel, withNone) => {
    const el = h("select", sel);
    el.append(h("option", { value: "" }, withNone ? t("common.none") : t("new.choose_dataset")));
    for (const d of datasets) el.append(h("option", { value: d.dataset_id }, t("new.dataset_option", { filename: d.filename, rows: fmt.int(d.n_rows), id: d.dataset_id })));
    return el;
  };
  const trainSel = options({ id: "train-ds", required: true }, false);
  const testSel = options({ id: "test-ds" }, true);
  const preview = h("div", { "aria-live": "polite" });

  async function showPreview() {
    clear(preview);
    if (!trainSel.value) return;
    try {
      const d = await api.dataset(trainSel.value);
      const cols = d.columns.map((c) => ({ key: c, label: c }));
      preview.append(h("details", {}, h("summary", {}, t("new.preview", { filename: d.filename, cols: d.n_cols })),
        table(cols, d.preview, { caption: t("new.preview_caption") })));
    } catch (e) { preview.append(h("p", { class: "small" }, errorText(e))); }
  }
  trainSel.addEventListener("change", showPreview);

  function uploader(label, target) {
    const input = h("input", { type: "file", accept: ".csv,text/csv", id: `up-${target.id}` });
    const btn = h("button", { type: "button", class: "ghost" }, t("new.upload"));
    btn.addEventListener("click", () => guard(btn, async () => {
      if (!input.files[0]) throw new Error(t("new.choose_file"));
      btn.textContent = t("new.uploading");
      try {
        const meta = await api.uploadDataset(input.files[0]);
        const opt = h("option", { value: meta.dataset_id }, t("new.dataset_option", { filename: meta.filename, rows: fmt.int(meta.n_rows), id: meta.dataset_id }));
        for (const sel of [trainSel, testSel]) sel.append(opt.cloneNode(true));
        target.value = meta.dataset_id;
        target.dispatchEvent(new Event("change"));
        toast(t("new.uploaded", { filename: meta.filename, rows: fmt.int(meta.n_rows) }));
      } finally { btn.textContent = t("new.upload"); }
    }));
    return h("div", { class: "row" }, h("label", { class: "visually-hidden", for: input.id }, label), input, btn);
  }

  const prompt = h("textarea", { id: "prompt", required: true, "aria-describedby": "prompt-hint" });
  const auto = h("input", { type: "checkbox", id: "auto", checked: true });
  const start = h("button", { type: "submit" }, t("new.submit"));
  const form = h("form", {},
    h("fieldset", {}, h("legend", {}, t("new.legend_data")),
      h("div", { class: "field" }, h("label", { for: "train-ds" }, t("new.train_label"), h("span", { class: "hint" }, t("new.train_hint"))), trainSel),
      uploader(t("new.upload_train"), trainSel),
      h("div", { class: "field", style: "margin-top:1rem" }, h("label", { for: "test-ds" }, t("new.test_label"), h("span", { class: "hint" }, t("new.test_hint"))), testSel),
      uploader(t("new.upload_test"), testSel),
      preview),
    h("fieldset", {}, h("legend", {}, t("new.legend_usecase")),
      h("div", { class: "field" }, h("label", { for: "prompt" }, t("new.prompt_label")),
        h("span", { class: "hint", id: "prompt-hint" }, t("new.prompt_hint")),
        prompt)),
    h("fieldset", {}, h("legend", {}, t("new.legend_budget")),
      h("div", { class: "radio-row", role: "radiogroup", "aria-label": t("new.budget_aria") },
        h("label", {}, h("input", { type: "radio", name: "preset", value: "quick", checked: true }), t("new.quick")),
        h("label", {}, h("input", { type: "radio", name: "preset", value: "full" }), t("new.full"))),
      h("div", { class: "check", style: "margin-top:0.5rem" }, h("label", {}, auto, t("new.auto")))),
    start);

  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    guard(start, async () => {
      if (!trainSel.value) throw new Error(t("new.need_train"));
      const run = await api.createRun({
        dataset_id: trainSel.value,
        test_dataset_id: testSel.value || null,
        prompt: prompt.value.trim(),
        budget_preset: form.preset.value,
        auto_approve: auto.checked,
      });
      location.hash = `#/runs/${run.id}`;
    });
  });

  view.append(h("h1", { tabindex: "-1" }, t("new.title")));
  if (!datasets.length) view.append(h("p", { class: "muted" }, t("new.no_datasets")));
  view.append(h("div", { class: "card" }, form));
  showPreview();
}

// ---------- run detail ----------
class RunView {
  constructor(id) {
    this.id = id;
    this.events = [];
    this.lastId = 0;
    this.es = null;
    this.timer = null;
    this.refreshing = null;
    this.data = {};
    this.el = {
      progress: h("div"), technicalProgress: h("div"), gate: h("div"), profile: h("div"), experiments: h("div"),
      evaluation: h("div"), predict: h("div"), modelTools: h("div"), summary: h("div", { "aria-live": "polite" }), resources: h("div"),
    };
    this.logList = h("ol", { class: "log", role: "log", "aria-live": "polite", "aria-label": t("log.aria") });
    this.showSteps = h("input", { type: "checkbox", id: "show-steps", checked: true });
    this.showSteps.addEventListener("change", () => this.renderLog(true));
    this.reasoningList = h("div", { class: "reasoning" });
    this.agentFilter = h("select", { id: "agent-filter" }, h("option", { value: "" }, t("reasoning.all_agents")));
    this.agentFilter.addEventListener("change", () => this.renderReasoning(true));
  }

  async mount() {
    this.title = h("h1", { tabindex: "-1" }, t("run.title"));
    this.heroCopy = h("p");
    this.heroAction = h("div", { class: "hero-action" });
    this.explanationText = h("div", { class: "explanation-text", "aria-live": "polite" });
    this.explanation = h("details", { class: "result-explanation" }, h("summary", {}, t("results.explain")), this.explanationText);
    this.explanation.addEventListener("toggle", () => {
      if (this.explanation.open) this.explainRun();
    });
    view.append(h("section", { class: "hero run-hero" }, this.title, this.heroCopy, this.heroAction), this.tabs());
    await this.refresh();
    if (this.disposed) return;
    this.addEvents(await api.events(this.id));
    if (this.disposed) return;
    this.connect();
    this.timer = setInterval(() => this.tickElapsed(), 1000);
  }

  tabs() {
    const sections = [
      ["overview", t("run.tab_overview"), this.el.gate, this.el.summary, this.el.predict, this.el.progress],
      ["comparison", t("run.tab_comparison"), this.el.experiments, this.el.evaluation],
      ["technical", t("run.tab_technical"), this.el.technicalProgress, this.el.resources, this.el.profile,
        this.el.modelTools, this.reasoningCard()],
      ["activity", t("run.tab_activity"), this.logCard()],
    ];
    const select = (index, focus = false) => {
      tabs.forEach((tab, i) => {
        tab.setAttribute("aria-selected", String(i === index));
        tab.tabIndex = i === index ? 0 : -1;
        panels[i].hidden = i !== index;
      });
      if (focus) tabs[index].focus();
    };
    const tabs = sections.map(([id, label], index) => h("button", {
      type: "button", role: "tab", id: `tab-${id}`, "aria-controls": `panel-${id}`,
      onclick: () => select(index),
      onkeydown: (event) => {
        const keys = { ArrowRight: (index + 1) % sections.length,
          ArrowLeft: (index + sections.length - 1) % sections.length, Home: 0, End: sections.length - 1 };
        if (event.key in keys) {
          event.preventDefault();
          select(keys[event.key], true);
        }
      },
    }, label));
    const panels = sections.map(([id, , ...content]) => h("div", {
      id: `panel-${id}`, role: "tabpanel", "aria-labelledby": `tab-${id}`, tabindex: 0,
    }, content));
    this.selectTab = (name) => select(sections.findIndex(([id]) => id === name));
    select(0);
    return h("div", { class: "run-tabs" }, h("div", { class: "tab-list", role: "tablist", "aria-label": t("run.tabs_aria") }, tabs), panels);
  }

  dispose() {
    this.disposed = true;
    this.disconnect();
    clearInterval(this.timer);
    clearTimeout(this.refreshing);
  }

  // live stream: the server closes it at gates/completion; reopen after approvals
  connect() {
    const st = this.data.run?.status;
    if (this.disposed || this.es || st === "completed" || st === "failed" || st === "awaiting_approval") return;
    const es = new EventSource(api.eventStreamUrl(this.id, this.lastId));
    this.es = es;
    const types = ["phase_started", "step", "decision", "gate_pending", "gate_passed", "gate_failed", "experiment_logged", "run_completed", "error"];
    for (const t of types) {
      es.addEventListener(t, (msg) => {
        const ev = JSON.parse(msg.data);
        this.addEvents([ev]);
        if (t !== "step") this.scheduleRefresh();
        if (t === "gate_pending" || t === "run_completed" || t === "error") this.disconnect();
      });
    }
    es.onerror = () => { this.disconnect(); this.scheduleRefresh(); };
  }

  disconnect() { this.es?.close(); this.es = null; }

  scheduleRefresh() {
    clearTimeout(this.refreshing);
    this.refreshing = setTimeout(() => this.refresh().catch((e) => toast(errorText(e), "error")), 250);
  }

  async refresh() {
    const epoch = this.refreshEpoch = (this.refreshEpoch || 0) + 1;
    const run = await api.run(this.id);
    const gate = (g) => run.gates.find((x) => x.id === g)?.status || "pending";
    const evaluated = ["G4", "G5"].some((g) => gate(g) !== "pending");
    const [spec, profile, experiments, evaluation, model, dataset, testDataset, decision] = await Promise.all([
      api.taskSpec(this.id),
      gate("G1") === "passed" || gate("G2") !== "pending" ? api.profile(this.id) : null,
      api.experiments(this.id),
      evaluated ? api.evaluation(this.id) : null,
      run.model_id ? api.model(run.model_id) : null,
      this.data.dataset ?? api.dataset(run.dataset_id).catch(() => null),
      run.test_dataset_id ? this.data.testDataset ?? api.dataset(run.test_dataset_id).catch(() => null) : null,
      evaluated || run.rollbacks ? api.decision(this.id) : null,
    ]);
    if (this.disposed || epoch !== this.refreshEpoch) return;
    const prev = this.data.run;
    this.data = { run, spec, profile, experiments, evaluation, model, dataset, testDataset, decision };
    this.renderHeadline();
    this.renderSummary();
    this.renderProgress();
    if (!prev || prev.status !== run.status || prev.phase !== run.phase || !this.el.gate.firstChild) this.renderGate();
    this.renderProfile();
    this.renderExperiments();
    this.renderEvaluation();
    this.renderResources();
    if (prev?.model_id !== run.model_id || prev?.status !== run.status || !this.el.predict.firstChild) this.renderPredict();
    renderSidebar(this.id);
    if (run.status === "queued" || run.status === "running") this.connect();
  }

  renderHeadline() {
    const { run, model, testDataset } = this.data;
    const complete = run.status === "completed";
    const hasPredictions = complete && Boolean(run.test_dataset_id);
    const count = testDataset?.n_rows;
    this.title.textContent = hasPredictions ? (count == null ? t("results.ready") : t("results.ready_count", { count: fmt.int(count) }))
      : complete ? t("results.ready_for_data") : run.status === "failed" ? t("run.title_failed")
      : run.status === "awaiting_approval" ? t("results.review") : t("results.training");
    this.heroCopy.textContent = hasPredictions ? (testDataset?.filename
      ? t("results.source_file", { filename: testDataset.filename }) : t("predict.ready_generic"))
      : complete ? t("results.upload") : run.prompt;
    clear(this.heroAction);
    if (hasPredictions) {
      this.heroAction.append(h("a", { class: "button", href: api.submissionUrl(this.id), download: true }, t("predict.download")));
    } else if (complete && model) {
      this.heroAction.append(h("button", {
        type: "button", onclick: () => {
          this.selectTab("overview");
          this.el.predict.querySelector("#batch-file")?.click();
        },
      }, t("results.choose_csv")));
    }
  }

  renderSummary() {
    const { run, evaluation } = this.data;
    if (run.status === "completed") {
      clear(this.el.summary).append(card(t("results.quality"), qualitySummary(evaluation), this.explanation));
      return;
    }
    const phaseText = {
      business_understanding: t("summary.phase_business_understanding"),
      data_understanding: t("summary.phase_data_understanding"),
      data_preparation: t("summary.phase_data_preparation"),
      modeling: t("summary.phase_modeling"),
      evaluation: t("summary.phase_evaluation"),
      deployment: t("summary.phase_deployment"),
    };
    const description = run.status === "failed" ? t("summary.failed")
      : run.status === "awaiting_approval" ? t("summary.awaiting")
      : phaseText[run.phase] || t("summary.preparing");
    clear(this.el.summary).append(card(t("summary.title_running"), h("p", { class: "plain-summary" }, description)));
  }

  async explainRun() {
    if (this.disposed || this.summaryPending || this.summary) return;
    this.summaryPending = true;
    this.explanationText.textContent = t("results.explaining");
    try {
      this.summary = await api.runSummary(this.id);
    } catch {
      this.summary = { source: "unavailable", tokens: null };
    } finally {
      this.summaryPending = false;
    }
    if (this.disposed) return;
    const { text, source, model } = this.summary;
    clear(this.explanationText).append(
      h("p", {}, text || plainResults(this.data)),
      h("p", { class: "small muted" }, source === "llm" ? t("summary.source_llm", { model }) : t("summary.source_measured")));
    this.renderResources();
  }

  // ----- progress -----
  renderProgress() {
    const { run } = this.data;
    const idx = PHASES.findIndex(([p]) => p === run.phase);
    const done = run.status === "completed" ? PHASES.length : idx;
    const steps = PHASES.map(([p, label], i) => {
      let cls = "", state = t("progress.pending");
      if (i < done) [cls, state] = ["done", t("progress.done")];
      else if (i === idx) {
        if (run.status === "failed") [cls, state] = ["failed", t("progress.failed")];
        else if (run.status === "awaiting_approval") [cls, state] = ["current", t("progress.waiting")];
        else if (run.status !== "completed") [cls, state] = ["current", t("progress.in_progress")];
      }
      return h("li", { class: cls, "aria-current": i === idx && run.status !== "completed" ? "step" : null },
        `${i + 1}. ${label()}`, h("span", { class: "state" }, state));
    });
    clear(this.el.progress);
    clear(this.el.technicalProgress);
    const container = run.status === "completed" ? this.el.technicalProgress : this.el.progress;
    container.append(card(t("progress.title"),
      h("ol", { class: "stepper", "aria-label": t("progress.aria") }, steps),
      run.error ? h("p", { class: "badge bad", role: "alert" }, run.error) : null));
  }

  renderResources() {
    const { run, model, experiments } = this.data;
    const selected = model?.model_name ?? scoredModels(experiments.filter((e) => e.kind !== "baseline"))[0]?.model;
    const tokens = Object.values(run.token_usage || {}).reduce((sum, n) => sum + n, 0) + (this.summary?.tokens || 0);
    const timings = Object.entries(run.phase_timings || {});
    const compute = timings.reduce((sum, [, value]) => sum + value, 0);
    const gates = run.gates.map((gate) => h("li", { title: gate.reason || "" },
      badge(...(GATE[gate.status] || ["", "?", gate.status]).slice(0, 2),
        `${gate.id} ${gate.label} · ${GATE[gate.status]?.[2]() ?? gate.status}`)));
    clear(this.el.resources).append(card(t("resources.title"),
      h("div", { class: "tiles" },
        metric(t("run.selected_model"), run.model_id ? modelName(selected) : "—", run.id),
        metric(t("run.elapsed"), this.elapsedText(), t("run.elapsed_note"), "elapsed"),
        metric(t("resources.processing"), timings.length ? seconds(compute) : "—", t("resources.processing_note")),
        metric(t("run.llm_usage"), fmt.int(tokens), this.summary && this.summary.tokens == null ? t("run.tokens_no_summary")
          : this.summary?.tokens ? t("results.tokens_with_explanation", { count: fmt.int(this.summary.tokens) }) : t("run.tokens"))),
      this.budgetTable(run),
      h("details", {}, h("summary", {}, t("resources.show_gates")), h("ul", { class: "gates" }, gates))));
  }

  /** Compute seconds and LLM tokens per phase from run_state.json (issue #8). */
  budgetTable(run) {
    const timings = run.phase_timings || {};
    const byPhase = run.tokens_by_phase || {};
    const rows = PHASES.filter(([p]) => p in timings || p in byPhase).map(([p, label]) => {
      const agents = Object.entries(byPhase[p] || {});
      const sum = (k) => agents.reduce((s, [, t]) => s + (t[k] || 0), 0);
      return { label: label(), seconds: timings[p], prompt: sum("prompt"), completion: sum("completion"),
        agents: agents.map(([a]) => a).join(", ") || "–" };
    });
    if (!rows.length) return null;
    return h("div", { style: "margin-top:0.5rem" },
      h("h3", {}, t("budget.time_by_step")),
      h("div", { class: "comparison", "aria-label": t("budget.aria") }, rows.filter((r) => r.seconds !== undefined).map((r) =>
        h("div", { class: "comparison-row phase-bar" },
          h("span", {}, r.label),
          h("div", { class: "comparison-track", "aria-hidden": "true" },
            h("span", { class: "comparison-fill", style: `width:${r.seconds / Math.max(1, ...Object.values(timings)) * 100}%` })),
          h("strong", {}, seconds(r.seconds))))),
      h("h3", {}, t("budget.breakdown")),
      table([
        { key: "label", label: t("budget.col_phase") },
        { key: "seconds", label: t("budget.col_seconds"), num: true, render: (r) => (r.seconds === undefined ? "–" : r.seconds.toFixed(1)) },
        { key: "prompt", label: t("budget.col_prompt"), num: true, render: (r) => fmt.int(r.prompt) },
        { key: "completion", label: t("budget.col_completion"), num: true, render: (r) => fmt.int(r.completion) },
        { key: "agents", label: t("budget.col_agents") },
      ], rows, { caption: t("budget.caption") }));
  }

  elapsedText() {
    const { run } = this.data;
    if (!run) return "";
    const end = run.status === "completed" || run.status === "failed" ? new Date(run.updated_at) : new Date();
    return fmt.duration(end - new Date(run.created_at));
  }

  tickElapsed() {
    const st = this.data.run?.status;
    const el = document.getElementById("elapsed");
    if (el && ["running", "queued", "awaiting_approval"].includes(st)) el.textContent = this.elapsedText();
    // fallback when the stream dropped (e.g. server restart): poll until it reconnects
    this.ticks = (this.ticks || 0) + 1;
    if (!this.es && (st === "running" || st === "queued") && this.ticks % 3 === 0) {
      this.refresh()
        .then(() => api.events(this.id, this.lastId))
        .then((evs) => this.addEvents(evs))
        .catch(() => { /* backend still down; try again next tick */ });
    }
  }

  // ----- gates -----
  renderGate() {
    const { run } = this.data;
    clear(this.el.gate);
    const waiting = run.gates.find((g) => g.status === "awaiting_approval");
    if (!waiting) return;
    if (waiting.id === "G1") this.el.gate.append(this.g1Form());
    else this.el.gate.append(this.g2Panel());
    this.el.gate.querySelector("h2")?.setAttribute("tabindex", "-1");
  }

  decisionControls(gateId, beforeApprove) {
    const comment = h("input", { type: "text", id: `${gateId}-comment`, placeholder: t("gate.comment_placeholder") });
    const approve = h("button", { type: "button" }, t("gate.approve"));
    const reject = h("button", { type: "button", class: "danger" }, t("gate.reject"));
    approve.addEventListener("click", () => guard(approve, async () => {
      if (beforeApprove) await beforeApprove();
      await api.decideGate(this.id, gateId, true, comment.value);
      toast(t("gate.approved_toast", { gate: gateId }));
      await this.refresh();
    }));
    reject.addEventListener("click", () => guard(reject, async () => {
      await api.decideGate(this.id, gateId, false, comment.value);
      toast(t("gate.rejected_toast", { gate: gateId }));
      await this.refresh();
    }));
    return h("div", {},
      h("div", { class: "field" }, h("label", { for: comment.id }, t("gate.comment")), comment),
      h("div", { class: "row" }, approve, reject));
  }

  g1Form() {
    const { spec, dataset } = this.data;
    if (!spec) return card(t("g1.checkpoint"), h("p", {}, t("g1.loading")));
    const columns = dataset?.columns || [spec.target, spec.id_column].filter(Boolean);
    const select = (id, value, values, none) => {
      const el = h("select", { id });
      if (none) el.append(h("option", { value: "" }, t("common.none")));
      for (const v of values) el.append(h("option", { value: v, selected: v === value }, v));
      return el;
    };
    const f = {
      task_type: select("f-task", spec.task_type, ["classification", "regression"]),
      target: select("f-target", spec.target, columns),
      id_column: select("f-id", spec.id_column, columns, true),
      group_column: select("f-group", spec.group_column, columns, true),
      primary: select("f-metric", spec.metric.primary, METRICS),
    };
    const field = (key, label, hint) => h("div", { class: "field" },
      h("label", { for: f[key].id }, label, hint ? h("span", { class: "hint" }, hint) : null), f[key]);

    const save = async () => {
      const edited = {
        ...spec,
        task_type: f.task_type.value,
        target: f.target.value,
        id_column: f.id_column.value || null,
        group_column: f.group_column.value || null,
        metric: { ...spec.metric, primary: f.primary.value },
      };
      edited.output = { ...spec.output, columns: [edited.id_column, edited.target].filter(Boolean) };
      if (JSON.stringify(edited) !== JSON.stringify(spec)) await api.putTaskSpec(this.id, edited);
    };

    return card(t("g1.title"),
      h("p", {}, t("g1.intro_before"),
        badge("info", "ⓘ", spec.source === "llm" ? t("g1.via_llm") : t("g1.via_rules")), t("g1.intro_after")),
      spec.open_questions?.length ? h("div", { role: "note" }, h("h3", {}, t("g1.open_questions")),
        h("ul", {}, spec.open_questions.map((q) => h("li", {}, q)))) : null,
      h("div", { class: "grid-2" },
        h("div", {}, field("task_type", t("g1.task_type")), field("target", t("g1.target"), t("g1.target_hint"))),
        h("div", {}, field("id_column", t("g1.id"), t("g1.id_hint")),
          field("group_column", t("g1.group"), t("g1.group_hint")))),
      field("primary", t("g1.metric")),
      spec.candidate_models?.length ? h("div", {}, h("h3", {}, t("g1.candidates")),
        h("ul", {}, spec.candidate_models.map((m) => h("li", { class: "small" }, `${m.name}: ${m.reason}`))),
        spec.excluded_models?.length ? h("ul", {}, spec.excluded_models.map((m) =>
          h("li", { class: "small muted" }, `✕ ${m.name}: ${m.reason}`))) : null) : null,
      this.decisionControls("G1", save));
  }

  g2Panel() {
    const { profile } = this.data;
    if (!profile) return card(t("g2.checkpoint"), h("p", {}, t("g2.loading")));
    const cv = profile.cv_strategy;
    const sc = profile.scope, dup = profile.duplicates, ov = profile.quality.test_overlap;
    return card(t("g2.title"),
      h("p", {}, t("g2.summary", { rows: fmt.int(profile.n_rows), cols: profile.n_cols, classes: profile.target.n_classes,
        ratio: fmt.num(profile.target.imbalance_ratio, 0) })),
      h("dl", { class: "grid-2" },
        h("div", {}, h("dt", { class: "muted small" }, t("g2.cv")),
          h("dd", {}, cv.group_column ? t("g2.cv_value_group", { kind: cv.kind, group: cv.group_column, n: cv.n_splits })
            : t("g2.cv_value", { kind: cv.kind, n: cv.n_splits })),
          cv.robustness_group_column ? h("dd", { class: "small" }, t("g2.robustness", { column: cv.robustness_group_column })) : null,
          h("dd", { class: "small muted" }, cv.reason)),
        h("div", {}, h("dt", { class: "muted small" }, t("g2.drop_title")),
          (profile.drop_candidates || []).length
            ? profile.drop_candidates.map((d) => h("dd", { class: "small" }, `${d.column}: ${d.reason.replace("_", "-")}, ${d.detail}`))
            : h("dd", {}, profile.drop.length ? profile.drop.join(", ") : t("common.none_lower"))),
        sc ? h("div", {}, h("dt", { class: "muted small" }, t("g2.training_data")),
          h("dd", {}, sc.sampled ? t("g2.sampled", { used: fmt.int(sc.rows_used), total: fmt.int(sc.rows_labelled) }) : t("g2.all_rows", { n: fmt.int(sc.rows_labelled) })),
          h("dd", { class: "small muted" }, `${sc.reason} · ${fmt.int(Math.round(sc.memory_mb))} MB`)) : null,
        h("div", {}, h("dt", { class: "muted small" }, t("g2.dups")),
          h("dd", {}, dup && dup.exact_rows ? t("g2.dups_value", { n: fmt.int(dup.exact_rows), groups: fmt.int(dup.groups), conflicting: fmt.int(dup.conflicting_label_groups) }) : t("common.none_lower")),
          ov ? h("dd", { class: "small muted" }, t("g2.overlap", { pct: fmt.pct(ov.rows_in_train, 1), n: fmt.int(ov.test_rows) }) +
            (Object.keys(ov.unseen_share).length ? t("g2.unseen", { columns: Object.keys(ov.unseen_share).join(", ") }) : t("g2.no_unseen"))) : null)),
      h("p", { class: "small muted" }, t("g2.group_hint")),
      this.decisionControls("G2"));
  }

  // ----- data profile -----
  renderProfile() {
    const { profile } = this.data;
    clear(this.el.profile);
    if (!profile) return;
    const dist = Object.entries(profile.target.distribution).sort((a, b) => b[1] - a[1]);
    const maxShare = dist[0]?.[1] || 1;
    const chart = barChart({
      title: t("profile.chart_title", { name: profile.target.name }),
      items: dist.map(([label, v]) => ({ label, value: v, tooltip: [fmt.pct(v, 2), t("profile.tooltip_rows", { label, rows: fmt.int(Math.round(v * profile.n_rows)) })] })),
      max: Math.min(1, Math.ceil(maxShare * 5) / 5),
      format: (v) => fmt.pct(v, v < 0.01 && v > 0 ? 1 : 0),
      tableColumns: [{ key: "label", label: t("profile.col_class") }, { key: "share", label: t("profile.col_share"), num: true }, { key: "rows", label: t("profile.col_rows"), num: true }],
      tableRows: dist.map(([label, v]) => ({ label, share: fmt.pct(v, 2), rows: fmt.int(Math.round(v * profile.n_rows)) })),
    });
    const cols = [...profile.columns].sort((a, b) => (b.mutual_info ?? -1) - (a.mutual_info ?? -1));
    this.el.profile.append(card(t("profile.title"),
      h("p", { class: "small muted" }, t("profile.metric_reco", { metric: METRIC_LABEL[profile.target.metric_reco] || profile.target.metric_reco })),
      profile.hypotheses.length ? h("ul", { class: "small" }, profile.hypotheses.map((x) => h("li", {}, x))) : null,
      h("div", { class: "stack" },
        h("div", {}, h("h3", {}, t("profile.class_dist")), chart),
        h("div", {}, h("h3", {}, t("profile.columns")),
          table([
            { key: "name", label: t("profile.col_column") },
            { key: "type", label: t("profile.col_type") },
            { key: "role", label: t("profile.col_role"), render: (c) => (c.role === "drop" ? badge("warn", "–", t("profile.role_drop")) : c.role === "group" ? badge("info", "◆", t("profile.role_group")) : c.role) },
            { key: "missing_ratio", label: t("profile.col_missing"), num: true, render: (c) => fmt.pct(c.missing_ratio, 1) },
            { key: "cardinality", label: t("profile.col_distinct"), num: true, render: (c) => fmt.int(c.cardinality) },
            { key: "mutual_info", label: "MI", num: true, render: (c) => fmt.num(c.mutual_info, 3) },
          ], cols, { caption: t("profile.caption") }))),
    ));
  }

  // ----- experiments -----
  renderExperiments() {
    const { experiments, evaluation, model, run } = this.data;
    clear(this.el.experiments);
    if (!experiments?.length) {
      this.el.experiments.append(card(t("run.tab_comparison"), h("p", {}, t("exp.empty"))));
      return;
    }
    const reference = referenceExperiment(experiments);
    const base = reference?.macro_f1 ?? evaluation?.baseline?.macro_f1;
    const winner = scoredModels(experiments.filter((e) => e.kind !== "baseline"))[0];
    const selected = run.status === "completed" && model?.model_name;
    const shownScore = selected ? evaluation?.metrics?.macro_f1 : winner?.macro_f1;
    const delta = shownScore != null && base != null ? shownScore - base : null;
    this.el.experiments.append(card(t("exp.title"),
      h("p", { class: "muted" }, t("exp.lead")),
      winner ? h("div", { class: "winner-note" },
        h("strong", {}, t(selected ? "exp.selected" : "exp.best", { name: modelName(selected || winner.model || winner.name) })),
        delta != null ? h("span", {}, t("exp.delta", { delta: `${delta >= 0 ? "+" : "−"}${fmt.num(Math.abs(delta), 3)}`,
          name: modelName(reference ? reference.model || reference.name : "decision_tree") })) : null) : null,
      base != null ? h("p", { class: "small muted" }, t("exp.ref_line")) : null,
      comparisonBars(experiments, base),
      h("details", {}, h("summary", {}, t("exp.show_metrics")), detailTable(experiments))));
  }

  // ----- evaluation -----
  renderEvaluation() {
    const { evaluation } = this.data;
    clear(this.el.evaluation);
    if (!evaluation) {
      this.renderDecision();
      return;
    }
    const m = evaluation.metrics, b = evaluation.baseline || {};
    const tiles = METRICS.map((k) => {
      const d = b[k] != null ? m[k] - b[k] : null;
      return h("div", { class: "tile" },
        h("div", { class: "label" }, METRIC_LABEL[k]),
        h("div", { class: "value" }, fmt.num(m[k], 3)),
        d != null ? h("div", { class: `delta ${d >= 0 ? "up" : "down"}` },
          t("eval.vs_baseline", { arrow: d >= 0 ? "▲" : "▼", delta: fmt.num(Math.abs(d), 3), baseline: fmt.num(b[k], 3) })) : null);
    });
    const fpr = evaluation.fpr;
    if (fpr) tiles.push(h("div", { class: "tile" },
      h("div", { class: "label" }, t("eval.fpr_label")),
      h("div", { class: "value" }, fmt.num(fpr.macro, 4)),
      h("div", { class: "delta" }, t("eval.fpr_note"))));
    const spread = evaluation.fold_spread;
    if (spread) tiles.push(h("div", { class: "tile" },
      h("div", { class: "label" }, t("eval.fold_label")),
      h("div", { class: "value" }, `± ${fmt.num(spread.std, 3)}`),
      h("div", { class: "delta" }, t("eval.fold_range", { min: fmt.num(spread.min, 3), max: fmt.num(spread.max, 3) }))));
    const per = Object.entries(evaluation.per_class).sort((a, b2) => a[1].f1 - b2[1].f1);
    const f1Chart = barChart({
      title: t("eval.f1_title"),
      items: per.map(([label, v]) => ({ label, value: v.f1, tooltip: [`F1 ${fmt.num(v.f1, 3)}`, label, t("eval.tip_pr", { precision: fmt.num(v.precision, 3), recall: fmt.num(v.recall, 3) }), fpr ? `FPR ${fmt.num(fpr.per_class[label], 4)}` : null, t("eval.tip_support", { n: fmt.int(v.support) })].filter(Boolean) })),
      max: 1,
      format: (v) => fmt.num(v, 2),
      tableColumns: [
        { key: "label", label: t("profile.col_class") },
        { key: "f1", label: "F1", num: true, render: (r) => fmt.num(r.f1, 3) },
        { key: "precision", label: t("eval.col_precision"), num: true, render: (r) => fmt.num(r.precision, 3) },
        { key: "recall", label: t("eval.col_recall"), num: true, render: (r) => fmt.num(r.recall, 3) },
        { key: "fpr", label: "FPR", num: true, render: (r) => (r.fpr == null ? "–" : fmt.num(r.fpr, 4)) },
        { key: "support", label: t("eval.col_support"), num: true, render: (r) => fmt.int(r.support) },
      ],
      tableRows: per.map(([label, v]) => ({ label, ...v, fpr: fpr?.per_class?.[label] })),
    });
    const checks = Object.entries(evaluation.checks || {});
    const rob = evaluation.robustness;
    const robNote = rob ? h("p", { class: "small" },
      h("strong", {}, t("eval.robustness")),
      t("eval.robustness_text", { score: fmt.num(rob.metrics.macro_f1, 3), column: rob.group_column,
        main: fmt.num(m.macro_f1, 3), drop: fmt.num(m.macro_f1 - rob.metrics.macro_f1, 3) }),
      h("span", { class: "muted" }, t("eval.robustness_note"))) : null;
    const weak = evaluation.weakest_classes || [];
    const weakNote = weak.length ? h("p", { class: "small" }, h("strong", {}, t("eval.weakest")),
      weak.map((w) => t("eval.weak_item", { label: w.label, f1: fmt.num(w.f1, 3), recall: fmt.num(w.recall, 3), n: fmt.int(w.support) })).join(" · ")) : null;
    const rc = evaluation.recomputed;
    const rcNote = rc ? h("p", { class: "small muted" }, rc.matches
      ? t("eval.recomputed_match")
      : t("eval.recomputed_diff", { diff: fmt.num(rc.max_abs_diff, 4) })) : null;
    this.el.evaluation.append(card(t("eval.title"),
      h("p", { class: "small muted" }, t("eval.lead")),
      h("div", { class: "tiles" }, tiles),
      rcNote,
      weakNote,
      robNote,
      checks.length ? h("ul", { class: "gates", "aria-label": t("eval.checks_aria") },
        checks.map(([k, ok]) => h("li", {}, badge(ok ? "good" : "bad", ok ? "✓" : "✕", k.replaceAll("_", " "))))) : null,
      h("div", { class: "stack" },
        h("div", {}, h("h3", {}, t("eval.f1_heading")), f1Chart),
        h("div", {}, h("h3", {}, t("eval.confusion")), confusionHeatmap({ labels: evaluation.labels, matrix: evaluation.confusion_matrix }))),
    ));
    this.renderDecision();
  }

  // validator Go / No-Go (#31): decision.json
  renderDecision() {
    const d = this.data.decision;
    if (!d) return;
    const go = d.verdict === "go";
    const action = { deploy: t("decision.deploy"), rollback: t("decision.rollback", { phase: (d.rollback_phase || "").replaceAll("_", " ") }),
      ship_best_so_far: t("decision.ship_best") }[d.action] || d.action;
    const status = { met: ["good", "✓"], not_met: ["bad", "✕"], not_measured: ["warn", "–"] };
    const statusText = { met: t("decision.status_met"), not_met: t("decision.status_not_met"),
      not_measured: t("decision.status_not_measured") };
    this.el.evaluation.append(card(t("decision.title"),
      h("p", {}, badge(go ? "good" : "bad", go ? "✓" : "✕", go ? "Go" : "No-Go"), ` → ${action}`,
        d.rollbacks_used ? h("span", { class: "muted" }, t("decision.rollbacks", { n: d.rollbacks_used })) : null),
      h("p", { class: "small" }, d.reason),
      h("h3", {}, t("decision.criteria")),
      h("ul", { class: "gates", "aria-label": t("decision.criteria") },
        d.criteria.map((c) => h("li", {}, badge(...status[c.status], `${c.name.replaceAll("_", " ")}: ${statusText[c.status] ?? c.status.replaceAll("_", " ")}`),
          h("span", { class: "small muted" }, ` ${c.detail}`)))),
      h("h3", {}, t("decision.leakage")),
      d.leakage_findings.length
        ? h("ul", { "aria-label": t("decision.leakage") }, d.leakage_findings.map((f) => h("li", { class: "small" },
          badge(f.severity === "hard" ? "bad" : "warn", f.severity === "hard" ? "✕" : "!", f.severity), ` ${f.detail}`)))
        : h("p", { class: "small muted" }, t("decision.no_leakage")),
    ));
  }

  // ----- predict -----
  renderPredict() {
    const { run, model } = this.data;
    clear(this.el.predict);
    clear(this.el.modelTools);
    if (!model || run.status !== "completed") return;
    const hasFile = Boolean(run.test_dataset_id);
    const file = h("input", { type: "file", id: "batch-file", accept: ".csv,text/csv" });
    const batch = h("button", { type: "button", disabled: true, class: hasFile ? "ghost" : "" }, t("predict.generate"));
    const result = h("p", { class: "small muted", role: "status", hidden: true });
    file.addEventListener("change", () => { batch.disabled = !file.files.length; });
    batch.addEventListener("click", () => guard(batch, async () => {
      const input = file.files[0];
      if (!input) return;
      result.hidden = false;
      result.textContent = t("predict.generating");
      file.disabled = true;
      try {
        const blob = await api.predictBatch(run.model_id, input);
        const filename = `${input.name.replace(/\.csv$/i, "")}_predictions.csv`;
        downloadBlob(blob, filename);
        result.textContent = t("predict.downloaded", { filename });
      } catch (error) {
        result.textContent = t("predict.failed", { error: errorText(error) });
      } finally {
        file.disabled = false;
      }
    }));
    const upload = h("div", { class: "prediction-upload" },
      h("p", { class: "small muted" }, t("predict.upload_hint")),
      h("div", { class: "row" }, h("label", { for: file.id, class: "visually-hidden" }, t("predict.file_label")), file, batch),
      result);
    const downloads = h("div", { class: "row", hidden: true },
      h("a", { class: "button ghost", href: api.projectUrl(this.id), download: "" }, t("predict.download_project")),
      h("a", { class: "button ghost", href: api.modelCardUrl(this.id), download: "" }, t("predict.download_card")));
    const cardText = h("details", { class: "llm", hidden: true }, h("summary", {}, t("predict.read_card")), h("pre"));
    api.modelCard(this.id).then((text) => {
      if (text == null || !cardText.isConnected) return;
      downloads.hidden = false;
      cardText.hidden = false;
      cardText.querySelector("pre").textContent = text;
    }).catch(() => { /* Older runs may not have a model card. */ });
    const savedPreview = h("div", {});
    this.el.predict.append(card(hasFile ? t("results.prediction_file") : t("predict.upload_title"),
      hasFile ? savedPreview : upload,
      hasFile ? h("details", {}, h("summary", {}, t("predict.another")), upload) : null));
    this.el.modelTools.append(card(t("results.model_tools"), downloads, cardText, this.samplePrediction(model, run)));
    if (hasFile) {
      api.submissionPreview(this.id).then((preview) => {
        if (preview?.rows?.length && savedPreview.isConnected) {
          savedPreview.append(h("details", {},
            h("summary", {}, t("predict.preview")), previewTable(preview)));
        }
      }).catch(() => { /* The full CSV is still available through the download. */ });
    }
  }

  samplePrediction(model, run) {
    const rowsInput = h("textarea", { id: "rows", class: "code" }, "[]");
    const topK = h("input", { type: "number", id: "topk", min: 1, max: Math.min(20, model.classes.length),
      value: Math.min(3, model.classes.length) });
    const explain = h("input", { type: "checkbox", id: "explain" });
    const out = h("div", { "aria-live": "polite" });
    const sample = h("button", { type: "button", class: "ghost" }, t("sample.load"));
    const go = h("button", { type: "button", class: "ghost" }, t("sample.predict"));

    sample.addEventListener("click", () => guard(sample, async () => {
      const ds = await api.dataset(run.test_dataset_id || run.dataset_id);
      const rows = ds.preview.slice(0, 5).map((r) => {
        const copy = { ...r };
        delete copy[model.target];
        return copy;
      });
      rowsInput.value = JSON.stringify(rows, null, 2);
    }));
    go.addEventListener("click", () => guard(go, async () => {
      let rows;
      try { rows = JSON.parse(rowsInput.value); } catch { throw new Error(t("sample.bad_json")); }
      if (!Array.isArray(rows)) rows = [rows];
      if (!rows.length) throw new Error(t("sample.no_rows"));
      const res = await api.predict(run.model_id, { rows, top_k: Number(topK.value) || 1, explain: explain.checked });
      clear(out).append(table([
        { key: "row_id", label: t("sample.col_row"), render: (p) => p.row_id ?? "–" },
        { key: "label", label: t("sample.col_prediction") },
        { key: "confidence", label: t("sample.col_score"), render: (p) => fmt.pct(p.confidence, 1) },
        { key: "top_k", label: t("sample.col_others"), render: (p) => p.top_k.slice(1).map((c) => `${c.label} ${fmt.pct(c.probability, 1)}`).join(", ") || "–" },
        ...(explain.checked ? [{ key: "explanation", label: t("sample.col_explanation"), wrap: true }] : []),
      ], res.predictions, { caption: t("sample.caption") }));
    }));
    return h("details", { class: "advanced-prediction" }, h("summary", {}, t("sample.title")),
      h("p", { class: "small muted" }, t("sample.lead")),
      h("div", { class: "field" }, h("label", { for: rowsInput.id }, t("sample.rows_label")), rowsInput),
      h("div", { class: "row" }, h("label", { for: topK.id }, t("sample.topk")), h("span", { class: "guess-count" }, topK),
        h("label", {}, explain, " ", t("sample.explain")), sample, go),
      out);
  }

  // ----- session log -----
  logCard() {
    const jsonBtn = h("button", { type: "button", class: "ghost" }, t("log.export_json"));
    const xmlBtn = h("button", { type: "button", class: "ghost" }, t("log.export_xml"));
    jsonBtn.addEventListener("click", () => exportJson(this.data.run, this.events));
    xmlBtn.addEventListener("click", () => exportXml(this.data.run, this.events));
    return h("section", { class: "card console-card", "aria-labelledby": "h-log" },
      h("div", { class: "card-head" }, h("h2", { id: "h-log" }, t("run.tab_activity")),
        h("div", { class: "row" }, h("label", {}, this.showSteps, " ", t("log.show_steps")), jsonBtn, xmlBtn)),
      this.logList);
  }

  addEvents(evs) {
    const fresh = evs.filter((e) => e.id > this.lastId);
    if (!fresh.length) return;
    this.events.push(...fresh);
    this.lastId = fresh[fresh.length - 1].id;
    this.renderLog(false, fresh);
    this.renderReasoning(false, fresh);
  }

  // ----- agent reasoning -----
  reasoningCard() {
    return h("section", { class: "card", "aria-labelledby": "h-reasoning" },
      h("div", { class: "card-head" }, h("h2", { id: "h-reasoning" }, t("reasoning.title")),
        h("div", { class: "row" }, h("label", { for: "agent-filter", style: "margin:0" }, t("reasoning.agent")), this.agentFilter)),
      h("p", { class: "small muted" },
        t("reasoning.lead")),
      this.reasoningList);
  }

  renderReasoning(full, fresh) {
    const list = this.reasoningList;
    if (full) clear(list);
    const items = (full ? this.events : fresh).filter((e) => e.type === "decision");
    for (const e of items) {
      const d = e.data;
      if (![...this.agentFilter.options].some((o) => o.value === d.agent)) {
        this.agentFilter.append(h("option", { value: d.agent }, d.agent));
      }
      if (this.agentFilter.value && this.agentFilter.value !== d.agent) continue;
      const phase = PHASES.find(([p]) => p === e.phase)?.[1]() ?? "";
      let group = list.querySelector(`[data-phase="${e.phase}"]`);
      if (!group) {
        group = h("div", { class: "phase-group", dataset: { phase: e.phase || "" } }, h("h3", {}, phase || t("reasoning.other")));
        list.append(group);
      }
      group.append(decisionItem(d, e));
    }
    if (!list.firstChild) list.append(h("p", { class: "empty" }, t("reasoning.empty")));
    else list.querySelector(".empty")?.remove();
  }

  renderLog(full, fresh) {
    const list = this.logList;
    const items = full ? this.events : fresh;
    if (full) clear(list);
    for (const e of items) {
      if (e.type === "step" && !this.showSteps.checked) continue;
      const phase = PHASES.find(([p]) => p === e.phase)?.[1]() ?? "";
      list.append(h("li", { class: e.type },
        h("span", { class: "t" }, fmt.time(e.ts)),
        h("span", { class: "k" }, e.type.replaceAll("_", " ")),
        h("span", {}, e.type === "phase_started" ? phase || e.message : `${phase ? `${phase}: ` : ""}${e.message}`)));
    }
    list.scrollTop = list.scrollHeight;
  }
}

function decisionItem(d, e) {
  const src = { rules: ["", "⚙", t("reasoning.src_rules")], llm: ["good", "✦", "LLM"], metrics: ["info", "▤", t("reasoning.src_metrics")] }[d.source] || ["", "", d.source];
  const inputs = Object.entries(d.inputs || {});
  return h("details", { class: "decision-item" },
    h("summary", {},
      h("span", { class: "d-agent" }, d.agent),
      h("span", { class: "d-title" }, d.title),
      h("span", { class: "d-decision" }, "→ ", d.decision),
      badge(...src),
      h("span", { class: "t muted small" }, fmt.time(e.ts))),
    h("div", { class: "d-body" },
      d.rationale?.length ? [h("h4", {}, t("reasoning.why")), h("ul", {}, d.rationale.map((r) => h("li", {}, r)))] : null,
      d.alternatives?.length ? [h("h4", {}, t("reasoning.rejected")),
        h("ul", {}, d.alternatives.map((a) => h("li", {}, h("strong", {}, a.option), ": ", a.why_not)))] : null,
      inputs.length ? [h("h4", {}, t("reasoning.inputs")), h("dl", { class: "kv" },
        inputs.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, typeof v === "object" ? JSON.stringify(v) : String(v))]))] : null,
      d.llm?.length ? [h("h4", {}, d.llm.length > 1 ? t("reasoning.exchanges") : t("reasoning.exchange")),
        d.llm.map((x, i) => h("details", { class: "llm" },
          h("summary", {}, `#${i + 1} ${x.model}${x.tokens ? t("reasoning.tokens", { n: fmt.int(x.tokens) }) : ""}`),
          h("h5", {}, t("reasoning.system")), h("pre", {}, x.system),
          h("h5", {}, t("reasoning.prompt")), h("pre", {}, x.user),
          h("h5", {}, t("reasoning.response")), h("pre", {}, x.response)))] : null,
    ));
}

// ---------- router ----------
async function route() {
  current?.dispose();
  current = null;
  clear(view);
  const hash = location.hash || "#/";
  const m = hash.match(/^#\/runs\/([\w-]+)/);
  try {
    if (m) {
      current = new RunView(m[1]);
      await current.mount();
    } else if (hash.startsWith("#/new")) {
      await newRunView();
    } else {
      homeView();
    }
  } catch (e) {
    view.append(card(t("common.error_title"), h("p", { role: "alert" }, errorText(e))));
  }
  renderSidebar(m?.[1]);
  view.querySelector("h1, h2")?.focus({ preventScroll: true });
}

// ---------- theme ----------
function initTheme() {
  const btn = document.getElementById("theme-toggle");
  const stored = localStorage.getItem("theme");
  const dark = stored ? stored === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  const apply = (d) => {
    document.documentElement.dataset.theme = d ? "dark" : "light";
    btn.setAttribute("aria-pressed", String(d));
    localStorage.setItem("theme", d ? "dark" : "light");
  };
  apply(dark);
  btn.addEventListener("click", () => {
    apply(document.documentElement.dataset.theme !== "dark");
    current?.renderEvaluation(); // heatmap colors depend on the theme
  });
}

// ---------- language ----------
function initLang() {
  const buttons = document.querySelectorAll(".lang-toggle [data-lang]");
  const sync = () => buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === getLang())));
  buttons.forEach((b) => b.addEventListener("click", () => setLang(b.dataset.lang)));
  translateStatic();
  sync();
  // Re-render labels and use the new language for future explanations.
  onLangChange(() => { sync(); renderAgents(); route(); });
}

initLang();
initTheme();
document.getElementById("refresh-runs").addEventListener("click", () => renderSidebar(current?.id));
window.addEventListener("hashchange", route);
renderAgents();
route();
