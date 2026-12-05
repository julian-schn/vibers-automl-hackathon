// AutoML Runs frontend: hash router + three views (home, new run, run detail).

import { api } from "./api.js";
import { barChart, confusionHeatmap } from "./charts.js";
import { comparisonBars, detailTable, metric, modelName, plainResults, previewTable, referenceExperiment, scoredModels, seconds } from "./dashboard.js";
import { clear, downloadBlob, fmt, h, table, toast } from "./dom.js";
import { exportJson, exportXml } from "./sessionlog.js";

const PHASES = [
  ["business_understanding", "Understand task"],
  ["data_understanding", "Inspect data"],
  ["data_preparation", "Prepare data"],
  ["modeling", "Train models"],
  ["evaluation", "Check quality"],
  ["deployment", "Make predictions"],
];
const STATUS = {
  queued: ["info", "◷", "Queued"],
  running: ["info", "▶", "Running"],
  awaiting_approval: ["warn", "!", "Needs approval"],
  completed: ["good", "✓", "Completed"],
  failed: ["bad", "✕", "Failed"],
};
const GATE = {
  pending: ["", "○", "pending"],
  awaiting_approval: ["warn", "!", "awaiting you"],
  passed: ["good", "✓", "passed"],
  failed: ["bad", "✕", "failed"],
};
const METRICS = ["macro_f1", "balanced_accuracy", "weighted_f1", "accuracy"];
const METRIC_LABEL = { macro_f1: "Macro-F1", balanced_accuracy: "Balanced accuracy", weighted_f1: "Weighted-F1", accuracy: "Accuracy" };

const view = document.getElementById("view");
let current = null; // active run controller, disposed on navigation

// ---------- shared bits ----------
function badge(kind, icon, text) {
  return h("span", { class: `badge ${kind}` }, h("span", { "aria-hidden": "true" }, icon), text);
}
const statusBadge = (st) => badge(...(STATUS[st] || ["", "?", st]));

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
    if (!runs.length) list.append(h("li", { class: "empty small" }, "No runs yet."));
    for (const r of runs) {
      list.append(h("li", {}, h("a", { href: `#/runs/${r.id}`, "aria-current": r.id === activeId ? "page" : null },
        h("span", { class: "run-title" }, r.prompt.split("\n")[0] || r.id),
        h("span", { class: "row small" }, statusBadge(r.status), h("span", { class: "muted" }, fmt.time(r.created_at))),
      )));
    }
  } catch (e) {
    clear(list).append(h("li", { class: "small" }, `Backend unreachable: ${errorText(e)}`));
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
        a.mode === "llm" ? `LLM · ${a.model}` : "rule-based"))));
  } catch { /* sidebar is optional */ }
}

// ---------- home ----------
function homeView() {
  view.append(h("section", { class: "hero home-hero" },
    h("h1", { tabindex: "-1" }, "Turn a spreadsheet into predictions"),
    h("p", {}, "Give the app examples with known answers. It trains several models, compares them and gives you a file of predictions for new rows."),
    h("a", { class: "button", href: "#/new" }, "Start training")),
    h("div", { class: "home-steps" },
      card("Add your data", h("p", {}, "Upload a CSV with the answers the model should learn. You can also add a CSV of rows you want predictions for.")),
      card("Describe the goal", h("p", {}, "For example, “Predict the right retail contact for each product.”")),
      card("Read the results", h("p", {}, "See which model worked best, then download your predictions."))));
}

// ---------- new run ----------
async function newRunView() {
  const datasets = await api.datasets().catch(() => []);
  const options = (sel, withNone) => {
    const el = h("select", sel);
    el.append(h("option", { value: "" }, withNone ? "None" : "Choose a dataset…"));
    for (const d of datasets) el.append(h("option", { value: d.dataset_id }, `${d.filename} · ${fmt.int(d.n_rows)} rows · ${d.dataset_id}`));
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
      preview.append(h("details", {}, h("summary", {}, `Preview ${d.filename} (${d.n_cols} columns, first 20 rows)`),
        table(cols, d.preview, { caption: "Dataset preview" })));
    } catch (e) { preview.append(h("p", { class: "small" }, errorText(e))); }
  }
  trainSel.addEventListener("change", showPreview);

  function uploader(label, target) {
    const input = h("input", { type: "file", accept: ".csv,text/csv", id: `up-${target.id}` });
    const btn = h("button", { type: "button", class: "ghost" }, "Upload");
    btn.addEventListener("click", () => guard(btn, async () => {
      if (!input.files[0]) throw new Error("Choose a CSV file first.");
      btn.textContent = "Uploading…";
      try {
        const meta = await api.uploadDataset(input.files[0]);
        const opt = h("option", { value: meta.dataset_id }, `${meta.filename} · ${fmt.int(meta.n_rows)} rows · ${meta.dataset_id}`);
        for (const sel of [trainSel, testSel]) sel.append(opt.cloneNode(true));
        target.value = meta.dataset_id;
        target.dispatchEvent(new Event("change"));
        toast(`Uploaded ${meta.filename}: ${fmt.int(meta.n_rows)} rows`);
      } finally { btn.textContent = "Upload"; }
    }));
    return h("div", { class: "row" }, h("label", { class: "visually-hidden", for: input.id }, label), input, btn);
  }

  const prompt = h("textarea", { id: "prompt", required: true, "aria-describedby": "prompt-hint" });
  const auto = h("input", { type: "checkbox", id: "auto", checked: true });
  const start = h("button", { type: "submit" }, "Train and compare models");
  const form = h("form", {},
    h("fieldset", {}, h("legend", {}, "1 · Data"),
      h("div", { class: "field" }, h("label", { for: "train-ds" }, "Training data", h("span", { class: "hint" }, "Choose a CSV that includes the answers, such as the correct contact or digit.")), trainSel),
      uploader("Upload training CSV", trainSel),
      h("div", { class: "field", style: "margin-top:1rem" }, h("label", { for: "test-ds" }, "Data to predict (optional)", h("span", { class: "hint" }, "Choose new rows to classify. Predictions are created automatically when training finishes.")), testSel),
      uploader("Upload CSV to predict", testSel),
      preview),
    h("fieldset", {}, h("legend", {}, "2 · Use case"),
      h("div", { class: "field" }, h("label", { for: "prompt" }, "What should be predicted?"),
        h("span", { class: "hint", id: "prompt-hint" }, "Plain language. Naming the target column helps, e.g. “Route every SKU to the right contact”."),
        prompt)),
    h("fieldset", {}, h("legend", {}, "3 · Budget"),
      h("div", { class: "radio-row", role: "radiogroup", "aria-label": "Budget preset" },
        h("label", {}, h("input", { type: "radio", name: "preset", value: "quick", checked: true }), "Quick comparison"),
        h("label", {}, h("input", { type: "radio", name: "preset", value: "full" }), "Full comparison")),
      h("div", { class: "check", style: "margin-top:0.5rem" }, h("label", {}, auto, "Auto-approve checkpoints G1 and G2"))),
    start);

  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    guard(start, async () => {
      if (!trainSel.value) throw new Error("Select or upload training data.");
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

  view.append(h("h1", { tabindex: "-1" }, "Train a model"));
  if (!datasets.length) view.append(h("p", { class: "muted" }, "No datasets yet. Upload a CSV below."));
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
      progress: h("div"), gate: h("div"), profile: h("div"), experiments: h("div"),
      evaluation: h("div"), predict: h("div"), summary: h("div", { "aria-live": "polite" }), resources: h("div"),
    };
    this.logList = h("ol", { class: "log", role: "log", "aria-live": "polite", "aria-label": "Session log" });
    this.showSteps = h("input", { type: "checkbox", id: "show-steps", checked: true });
    this.showSteps.addEventListener("change", () => this.renderLog(true));
    this.reasoningList = h("div", { class: "reasoning" });
    this.agentFilter = h("select", { id: "agent-filter" }, h("option", { value: "" }, "All agents"));
    this.agentFilter.addEventListener("change", () => this.renderReasoning(true));
  }

  async mount() {
    this.title = h("h1", { tabindex: "-1" }, "Training results");
    this.heroStatus = h("div", { class: "hero-status" });
    this.heroMetrics = h("div", { class: "tiles hero-metrics" });
    view.append(h("section", { class: "hero run-hero" }, this.heroStatus, this.title, this.heroMetrics), this.tabs());
    await this.refresh();
    if (this.disposed) return;
    this.addEvents(await api.events(this.id));
    if (this.disposed) return;
    this.connect();
    this.timer = setInterval(() => this.tickElapsed(), 1000);
  }

  tabs() {
    const sections = [
      ["overview", "Overview", this.el.gate, this.el.summary, this.el.predict, this.el.progress],
      ["comparison", "Model comparison", this.el.experiments, this.el.evaluation],
      ["technical", "Technical details", this.el.resources, this.el.profile, this.reasoningCard()],
      ["activity", "Activity log", this.logCard()],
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
    select(0);
    return h("div", { class: "run-tabs" }, h("div", { class: "tab-list", role: "tablist", "aria-label": "Run results" }, tabs), panels);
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
    const { run, evaluation, model, spec, experiments } = this.data;
    const ready = run.status === "completed";
    const score = evaluation?.metrics?.macro_f1;
    const tokens = Object.values(run.token_usage || {}).reduce((sum, n) => sum + n, 0);
    const total = tokens + (this.summary?.tokens || 0);
    const selected = model?.model_name ?? scoredModels(experiments.filter((e) => e.kind !== "baseline"))[0]?.model;
    this.title.textContent = ready ? "Your model is ready" : run.status === "failed" ? "This run needs attention" : "Training results";
    clear(this.heroStatus).append(statusBadge(run.status),
      h("span", { class: "hero-run-id" }, run.id));
    clear(this.heroMetrics).append(
      metric(ready ? "Selected model" : "What to predict", ready ? modelName(selected) : (spec?.target || "From your instructions")),
      metric("Validation score", fmt.num(score, 3), "Macro-F1 · up to 1.000"),
      metric("Elapsed time", this.elapsedText(), "Includes time waiting for approval", "elapsed"),
      metric("Language model usage", fmt.int(total), this.summaryPending ? "Tokens · summary pending"
        : this.summary?.source !== "disabled" && this.summary && this.summary.tokens == null ? "Recorded tokens · summary usage unavailable"
        : "Recorded tokens"));
  }

  renderSummary() {
    const { run, spec } = this.data;
    const complete = run.status === "completed";
    const phaseText = {
      business_understanding: "Reading your goal and finding the column to predict.",
      data_understanding: "Checking the table and deciding how to measure results fairly.",
      data_preparation: "Preparing the columns the models will learn from.",
      modeling: "Training candidates and comparing them on reserved rows.",
      evaluation: "Checking the winning candidate against simple reference models.",
      deployment: "Saving the winning model and preparing predictions if you provided a CSV.",
    };
    const description = complete ? this.summary?.text || plainResults(this.data)
      : run.status === "failed" ? "Open the Activity log for the last completed step and the error details."
      : run.status === "awaiting_approval" ? "Review the requested check above to continue training."
      : phaseText[run.phase] || "Getting your run ready.";
    const source = this.summary?.source === "llm" ? `Language model · ${this.summary.model}`
      : this.summaryPending ? "Measured results · preparing a language-model summary"
      : this.summary?.source === "unavailable" ? "Measured results · language model unavailable"
      : complete ? "Summary from measured results" : null;
    clear(this.el.summary).append(card(complete ? "What the results mean" : "What is happening",
      source ? h("p", { class: "summary-source small" }, source) : null,
      h("p", { class: "plain-summary" }, description),
      !complete && spec && run.prompt ? h("p", { class: "small muted" }, run.prompt) : null));
    if (complete && !this.summary && !this.summaryPending) {
      this.summaryPending = true;
      api.runSummary(this.id).then((result) => { this.summary = result; })
        .catch(() => { this.summary = { source: "unavailable", tokens: null }; })
        .finally(() => {
          if (this.disposed) return;
          this.summaryPending = false;
          this.renderSummary();
          this.renderHeadline();
          this.renderResources();
        });
    }
  }

  // ----- progress -----
  renderProgress() {
    const { run } = this.data;
    const idx = PHASES.findIndex(([p]) => p === run.phase);
    const done = run.status === "completed" ? PHASES.length : idx;
    const steps = PHASES.map(([p, label], i) => {
      let cls = "", state = "pending";
      if (i < done) [cls, state] = ["done", "done"];
      else if (i === idx) {
        if (run.status === "failed") [cls, state] = ["failed", "failed"];
        else if (run.status === "awaiting_approval") [cls, state] = ["current", "waiting for you"];
        else if (run.status !== "completed") [cls, state] = ["current", "in progress"];
      }
      return h("li", { class: cls, "aria-current": i === idx && run.status !== "completed" ? "step" : null },
        `${i + 1}. ${label}`, h("span", { class: "state" }, state));
    });
    clear(this.el.progress).append(card("Training progress",
      h("ol", { class: "stepper", "aria-label": "Training steps" }, steps),
      run.error ? h("p", { class: "badge bad", role: "alert" }, run.error) : null));
  }

  renderResources() {
    const { run } = this.data;
    const timings = Object.entries(run.phase_timings || {});
    const compute = timings.reduce((sum, [, value]) => sum + value, 0);
    const gates = run.gates.map((gate) => h("li", { title: gate.reason || "" },
      badge(...(GATE[gate.status] || ["", "?", gate.status]).slice(0, 2),
        `${gate.id} ${gate.label} · ${GATE[gate.status]?.[2] ?? gate.status}`)));
    clear(this.el.resources).append(card("Runtime and language model usage",
      h("div", { class: "tiles" },
        metric("Processing time", timings.length ? seconds(compute) : "—", "Completed steps, excluding time waiting for approval"),
        metric("Explanation tokens", this.summary?.source === "disabled" ? "0" : fmt.int(this.summary?.tokens),
          this.summary?.model ?? "Summary after training")),
      this.budgetTable(run),
      h("details", {}, h("summary", {}, "Show validation checkpoints"), h("ul", { class: "gates" }, gates))));
  }

  /** Compute seconds and LLM tokens per phase from run_state.json (issue #8). */
  budgetTable(run) {
    const timings = run.phase_timings || {};
    const byPhase = run.tokens_by_phase || {};
    const rows = PHASES.filter(([p]) => p in timings || p in byPhase).map(([p, label]) => {
      const agents = Object.entries(byPhase[p] || {});
      const sum = (k) => agents.reduce((s, [, t]) => s + (t[k] || 0), 0);
      return { label, seconds: timings[p], prompt: sum("prompt"), completion: sum("completion"),
        agents: agents.map(([a]) => a).join(", ") || "–" };
    });
    if (!rows.length) return null;
    return h("div", { style: "margin-top:0.5rem" },
      h("h3", {}, "Time spent by step"),
      h("div", { class: "comparison", "aria-label": "Processing time by step" }, rows.filter((r) => r.seconds !== undefined).map((r) =>
        h("div", { class: "comparison-row phase-bar" },
          h("span", {}, r.label),
          h("div", { class: "comparison-track", "aria-hidden": "true" },
            h("span", { class: "comparison-fill", style: `width:${r.seconds / Math.max(1, ...Object.values(timings)) * 100}%` })),
          h("strong", {}, seconds(r.seconds))))),
      h("h3", {}, "Token and runtime breakdown"),
      table([
        { key: "label", label: "Phase" },
        { key: "seconds", label: "Seconds", num: true, render: (r) => (r.seconds === undefined ? "–" : r.seconds.toFixed(1)) },
        { key: "prompt", label: "Prompt tokens", num: true, render: (r) => fmt.int(r.prompt) },
        { key: "completion", label: "Completion tokens", num: true, render: (r) => fmt.int(r.completion) },
        { key: "agents", label: "LLM agents" },
      ], rows, { caption: "Compute seconds and LLM tokens per phase" }));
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
    const comment = h("input", { type: "text", id: `${gateId}-comment`, placeholder: "Optional: what should change?" });
    const approve = h("button", { type: "button" }, "Confirm and continue");
    const reject = h("button", { type: "button", class: "danger" }, "Reject & redo phase");
    approve.addEventListener("click", () => guard(approve, async () => {
      if (beforeApprove) await beforeApprove();
      await api.decideGate(this.id, gateId, true, comment.value);
      toast(`${gateId} approved, continuing`);
      await this.refresh();
    }));
    reject.addEventListener("click", () => guard(reject, async () => {
      await api.decideGate(this.id, gateId, false, comment.value);
      toast(`${gateId} rejected, redoing the phase`);
      await this.refresh();
    }));
    return h("div", {},
      h("div", { class: "field" }, h("label", { for: comment.id }, "Comment"), comment),
      h("div", { class: "row" }, approve, reject));
  }

  g1Form() {
    const { spec, dataset } = this.data;
    if (!spec) return card("Checkpoint G1", h("p", {}, "Loading task spec…"));
    const columns = dataset?.columns || [spec.target, spec.id_column].filter(Boolean);
    const select = (id, value, values, none) => {
      const el = h("select", { id });
      if (none) el.append(h("option", { value: "" }, "None"));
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

    return card("Confirm what to predict",
      h("p", {}, "The requirements agent derived this from your description and the project documents ",
        badge("info", "ⓘ", spec.source === "llm" ? "via LLM" : "via rules"), ". Correct anything that is wrong, then approve."),
      spec.open_questions?.length ? h("div", { role: "note" }, h("h3", {}, "Open questions"),
        h("ul", {}, spec.open_questions.map((q) => h("li", {}, q)))) : null,
      h("div", { class: "grid-2" },
        h("div", {}, field("task_type", "Task type"), field("target", "Target column", "What to predict.")),
        h("div", {}, field("id_column", "Row ID column", "Not used as a feature."),
          field("group_column", "Group column", "Rows sharing a value stay in one CV fold. None = let the profiler decide."))),
      field("primary", "Primary metric"),
      spec.candidate_models?.length ? h("div", {}, h("h3", {}, "Model candidates (prefilter by hard constraints)"),
        h("ul", {}, spec.candidate_models.map((m) => h("li", { class: "small" }, `${m.name}: ${m.reason}`))),
        spec.excluded_models?.length ? h("ul", {}, spec.excluded_models.map((m) =>
          h("li", { class: "small muted" }, `✕ ${m.name}: ${m.reason}`))) : null) : null,
      this.decisionControls("G1", save));
  }

  g2Panel() {
    const { profile } = this.data;
    if (!profile) return card("Checkpoint G2", h("p", {}, "Loading profile…"));
    const cv = profile.cv_strategy;
    const sc = profile.scope, dup = profile.duplicates, ov = profile.quality.test_overlap;
    return card("Checkpoint G2 · confirm data profile",
      h("p", {}, `${fmt.int(profile.n_rows)} rows, ${profile.n_cols} columns, ${profile.target.n_classes} classes `,
        `(largest/smallest class ${fmt.num(profile.target.imbalance_ratio, 0)}×). Details in “Data profile” below.`),
      h("dl", { class: "grid-2" },
        h("div", {}, h("dt", { class: "muted small" }, "Cross-validation"),
          h("dd", {}, `${cv.kind}${cv.group_column ? ` on ${cv.group_column}` : ""}, ${cv.n_splits} folds`),
          cv.robustness_group_column ? h("dd", { class: "small" }, `Robustness check: grouped by ${cv.robustness_group_column} (full preset)`) : null,
          h("dd", { class: "small muted" }, cv.reason)),
        h("div", {}, h("dt", { class: "muted small" }, "Columns marked (data preparation removes them)"),
          (profile.drop_candidates || []).length
            ? profile.drop_candidates.map((d) => h("dd", { class: "small" }, `${d.column}: ${d.reason.replace("_", "-")}, ${d.detail}`))
            : h("dd", {}, profile.drop.length ? profile.drop.join(", ") : "none")),
        sc ? h("div", {}, h("dt", { class: "muted small" }, "Training data"),
          h("dd", {}, sc.sampled ? `stratified sample of ~${fmt.int(sc.rows_used)} / ${fmt.int(sc.rows_labelled)} rows` : `all ${fmt.int(sc.rows_labelled)} labelled rows`),
          h("dd", { class: "small muted" }, `${sc.reason} · ${fmt.int(Math.round(sc.memory_mb))} MB`)) : null,
        h("div", {}, h("dt", { class: "muted small" }, "Duplicate rows (kept)"),
          h("dd", {}, dup && dup.exact_rows ? `${fmt.int(dup.exact_rows)} repeats in ${fmt.int(dup.groups)} groups, ${fmt.int(dup.conflicting_label_groups)} with conflicting labels` : "none"),
          ov ? h("dd", { class: "small muted" }, `Test set: ${fmt.pct(ov.rows_in_train, 1)} of ${fmt.int(ov.test_rows)} rows occur exactly in train` +
            (Object.keys(ov.unseen_share).length ? `; unseen values in ${Object.keys(ov.unseen_share).join(", ")}` : "; no unseen categories")) : null)),
      h("p", { class: "small muted" }, "To make a grouping key the main split, start a new run and set the group column at checkpoint G1."),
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
      title: `Class distribution of ${profile.target.name}`,
      items: dist.map(([label, v]) => ({ label, value: v, tooltip: [fmt.pct(v, 2), `${label} · ≈${fmt.int(Math.round(v * profile.n_rows))} rows`] })),
      max: Math.min(1, Math.ceil(maxShare * 5) / 5),
      format: (v) => fmt.pct(v, v < 0.01 && v > 0 ? 1 : 0),
      tableColumns: [{ key: "label", label: "class" }, { key: "share", label: "share", num: true }, { key: "rows", label: "≈ rows", num: true }],
      tableRows: dist.map(([label, v]) => ({ label, share: fmt.pct(v, 2), rows: fmt.int(Math.round(v * profile.n_rows)) })),
    });
    const cols = [...profile.columns].sort((a, b) => (b.mutual_info ?? -1) - (a.mutual_info ?? -1));
    this.el.profile.append(card("Data profile",
      h("p", { class: "small muted" }, `Metric recommendation: ${METRIC_LABEL[profile.target.metric_reco] || profile.target.metric_reco}.`),
      profile.hypotheses.length ? h("ul", { class: "small" }, profile.hypotheses.map((x) => h("li", {}, x))) : null,
      h("div", { class: "stack" },
        h("div", {}, h("h3", {}, "Class distribution"), chart),
        h("div", {}, h("h3", {}, "Columns (by mutual information with the target)"),
          table([
            { key: "name", label: "column" },
            { key: "type", label: "type" },
            { key: "role", label: "role", render: (c) => (c.role === "drop" ? badge("warn", "–", "drop") : c.role === "group" ? badge("info", "◆", "group") : c.role) },
            { key: "missing_ratio", label: "missing", num: true, render: (c) => fmt.pct(c.missing_ratio, 1) },
            { key: "cardinality", label: "distinct", num: true, render: (c) => fmt.int(c.cardinality) },
            { key: "mutual_info", label: "MI", num: true, render: (c) => fmt.num(c.mutual_info, 3) },
          ], cols, { caption: "Column profile" }))),
    ));
  }

  // ----- experiments -----
  renderExperiments() {
    const { experiments, evaluation, model, run } = this.data;
    clear(this.el.experiments);
    if (!experiments?.length) {
      this.el.experiments.append(card("Model comparison", h("p", {}, "Scores will appear as each model finishes.")));
      return;
    }
    const reference = referenceExperiment(experiments);
    const base = reference?.macro_f1 ?? evaluation?.baseline?.macro_f1;
    const winner = scoredModels(experiments.filter((e) => e.kind !== "baseline"))[0];
    const selected = run.status === "completed" && model?.model_name;
    const shownScore = selected ? evaluation?.metrics?.macro_f1 : winner?.macro_f1;
    const delta = shownScore != null && base != null ? shownScore - base : null;
    this.el.experiments.append(card("Which model scored best?",
      h("p", { class: "muted" }, "The bars show how well each model did on reserved training rows. Macro-F1 ranges from 0 to 1 and gives every category equal weight."),
      winner ? h("div", { class: "winner-note" },
        h("strong", {}, `${selected ? "Selected" : "Best experiment"}: ${modelName(selected || winner.model || winner.name)}`),
        delta != null ? h("span", {}, `${delta >= 0 ? "+" : "−"}${fmt.num(Math.abs(delta), 3)} vs ${reference ? modelName(reference.model || reference.name) : "decision tree"}`) : null) : null,
      base != null ? h("p", { class: "small muted" }, "The vertical line marks the strongest reference model.") : null,
      comparisonBars(experiments, base),
      h("details", {}, h("summary", {}, "Show experiment metrics"), detailTable(experiments))));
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
          `${d >= 0 ? "▲" : "▼"} ${fmt.num(Math.abs(d), 3)} vs baseline ${fmt.num(b[k], 3)}`) : null);
    });
    const fpr = evaluation.fpr;
    if (fpr) tiles.push(h("div", { class: "tile" },
      h("div", { class: "label" }, "Macro FPR (lower is better)"),
      h("div", { class: "value" }, fmt.num(fpr.macro, 4)),
      h("div", { class: "delta" }, "share of other-class rows wrongly routed here")));
    const spread = evaluation.fold_spread;
    if (spread) tiles.push(h("div", { class: "tile" },
      h("div", { class: "label" }, "Macro-F1 across folds"),
      h("div", { class: "value" }, `± ${fmt.num(spread.std, 3)}`),
      h("div", { class: "delta" }, `min ${fmt.num(spread.min, 3)} · max ${fmt.num(spread.max, 3)}`)));
    const per = Object.entries(evaluation.per_class).sort((a, b2) => a[1].f1 - b2[1].f1);
    const f1Chart = barChart({
      title: "F1 per class, weakest first",
      items: per.map(([label, v]) => ({ label, value: v.f1, tooltip: [`F1 ${fmt.num(v.f1, 3)}`, label, `precision ${fmt.num(v.precision, 3)} · recall ${fmt.num(v.recall, 3)}`, fpr ? `FPR ${fmt.num(fpr.per_class[label], 4)}` : null, `support ${fmt.int(v.support)}`].filter(Boolean) })),
      max: 1,
      format: (v) => v.toFixed(2),
      tableColumns: [
        { key: "label", label: "class" },
        { key: "f1", label: "F1", num: true }, { key: "precision", label: "precision", num: true },
        { key: "recall", label: "recall", num: true },
        { key: "fpr", label: "FPR", num: true, render: (r) => (r.fpr == null ? "–" : fmt.num(r.fpr, 4)) },
        { key: "support", label: "support", num: true },
      ],
      tableRows: per.map(([label, v]) => ({ label, ...v, fpr: fpr?.per_class?.[label] })),
    });
    const checks = Object.entries(evaluation.checks || {});
    const rob = evaluation.robustness;
    const robNote = rob ? h("p", { class: "small" },
      h("strong", {}, "Robustness check: "),
      `Macro-F1 ${fmt.num(rob.metrics.macro_f1, 3)} on folds grouped by ${rob.group_column} `,
      `(main split ${fmt.num(m.macro_f1, 3)}, drop ${fmt.num(m.macro_f1 - rob.metrics.macro_f1, 3)}). `,
      h("span", { class: "muted" }, "Shows how much the score relies on groups that also appear in training.")) : null;
    const weak = evaluation.weakest_classes || [];
    const weakNote = weak.length ? h("p", { class: "small" }, h("strong", {}, "Weakest classes: "),
      weak.map((w) => `${w.label} (F1 ${fmt.num(w.f1, 3)}, recall ${fmt.num(w.recall, 3)}, n=${fmt.int(w.support)})`).join(" · ")) : null;
    const rc = evaluation.recomputed;
    const rcNote = rc ? h("p", { class: "small muted" }, rc.matches
      ? "The validator re-scored the saved predictions itself; the numbers match Phase 4."
      : `The validator's re-score differs from Phase 4 by ${fmt.num(rc.max_abs_diff, 4)}.`) : null;
    this.el.evaluation.append(card("Validation details",
      h("p", { class: "small muted" }, "Measured on rows held back during training. These scores describe validation and are separate from predictions for your uploaded CSV."),
      h("div", { class: "tiles" }, tiles),
      rcNote,
      weakNote,
      robNote,
      checks.length ? h("ul", { class: "gates", "aria-label": "Validator checks" },
        checks.map(([k, ok]) => h("li", {}, badge(ok ? "good" : "bad", ok ? "✓" : "✕", k.replaceAll("_", " "))))) : null,
      h("div", { class: "stack" },
        h("div", {}, h("h3", {}, "F1 per class"), f1Chart),
        h("div", {}, h("h3", {}, "Confusion matrix"), confusionHeatmap({ labels: evaluation.labels, matrix: evaluation.confusion_matrix }))),
    ));
    this.renderDecision();
  }

  // validator Go / No-Go (#31): decision.json
  renderDecision() {
    const d = this.data.decision;
    if (!d) return;
    const go = d.verdict === "go";
    const action = { deploy: "deploy", rollback: `roll back to ${(d.rollback_phase || "").replaceAll("_", " ")}`,
      ship_best_so_far: "ship the best model so far" }[d.action] || d.action;
    const status = { met: ["good", "✓"], not_met: ["bad", "✕"], not_measured: ["warn", "–"] };
    this.el.evaluation.append(card("Validator decision",
      h("p", {}, badge(go ? "good" : "bad", go ? "✓" : "✕", go ? "Go" : "No-Go"), ` → ${action}`,
        d.rollbacks_used ? h("span", { class: "muted" }, ` (rollbacks used: ${d.rollbacks_used} of 1)`) : null),
      h("p", { class: "small" }, d.reason),
      h("h3", {}, "Success criteria"),
      h("ul", { class: "gates", "aria-label": "Success criteria" },
        d.criteria.map((c) => h("li", {}, badge(...status[c.status], `${c.name.replaceAll("_", " ")}: ${c.status.replaceAll("_", " ")}`),
          h("span", { class: "small muted" }, ` ${c.detail}`)))),
      h("h3", {}, "Leakage findings"),
      d.leakage_findings.length
        ? h("ul", { "aria-label": "Leakage findings" }, d.leakage_findings.map((f) => h("li", { class: "small" },
          badge(f.severity === "hard" ? "bad" : "warn", f.severity === "hard" ? "✕" : "!", f.severity), ` ${f.detail}`)))
        : h("p", { class: "small muted" }, "No leakage found."),
    ));
  }

  // ----- predict -----
  renderPredict() {
    const { run, model, testDataset } = this.data;
    clear(this.el.predict);
    if (!model || run.status !== "completed") return;
    const hasFile = Boolean(run.test_dataset_id);
    const file = h("input", { type: "file", id: "batch-file", accept: ".csv,text/csv" });
    const batch = h("button", { type: "button", disabled: true, class: hasFile ? "ghost" : "" }, "Generate and download");
    const result = h("p", { class: "small muted", role: "status", hidden: true });
    file.addEventListener("change", () => { batch.disabled = !file.files.length; });
    batch.addEventListener("click", () => guard(batch, async () => {
      const input = file.files[0];
      if (!input) return;
      result.hidden = false;
      result.textContent = "Generating predictions…";
      file.disabled = true;
      try {
        const blob = await api.predictBatch(run.model_id, input);
        const filename = `${input.name.replace(/\.csv$/i, "")}_predictions.csv`;
        downloadBlob(blob, filename);
        result.textContent = `Downloaded ${filename}.`;
      } catch (error) {
        result.textContent = `Prediction failed. ${errorText(error)}`;
      } finally {
        file.disabled = false;
      }
    }));
    const upload = h("div", { class: "prediction-upload" },
      h("p", { class: "small muted" }, "Select a CSV with the same input columns as your training data."),
      h("div", { class: "row" }, h("label", { for: file.id, class: "visually-hidden" }, "CSV for predictions"), file, batch),
      result);
    const downloads = h("div", { class: "row", hidden: true },
      h("a", { class: "button ghost", href: api.projectUrl(this.id), download: "" }, "Download project (ZIP)"),
      h("a", { class: "button ghost", href: api.modelCardUrl(this.id), download: "" }, "Download model card"));
    const cardText = h("details", { class: "llm", hidden: true }, h("summary", {}, "Read model card"), h("pre"));
    api.modelCard(this.id).then((text) => {
      if (text == null || !cardText.isConnected) return;
      downloads.hidden = false;
      cardText.hidden = false;
      cardText.querySelector("pre").textContent = text;
    }).catch(() => { /* Older runs may not have a model card. */ });
    const savedPreview = h("div", {});
    this.el.predict.append(card("Predictions",
      hasFile ? h("div", { class: "prediction-ready" },
        h("div", {},
          h("h3", {}, "Your prediction file is ready"),
          h("p", { class: "small muted" }, testDataset
            ? `${testDataset.filename} · ${fmt.int(testDataset.n_rows)} predictions`
            : "Predictions were generated for the CSV selected at the start.")),
        h("a", { class: "button", href: api.submissionUrl(this.id), download: true }, "Download predictions (CSV)")) :
        h("h3", {}, "Upload a CSV for predictions"),
      hasFile ? savedPreview : null,
      hasFile ? h("details", {}, h("summary", {}, "Predict another CSV"), upload) : upload,
      this.samplePrediction(model, run),
      downloads, cardText));
    if (hasFile) {
      api.submissionPreview(this.id).then((preview) => {
        if (preview?.rows?.length && savedPreview.isConnected) {
          savedPreview.append(h("details", { open: true },
            h("summary", {}, "Preview of the first five predictions"), previewTable(preview)));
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
    const sample = h("button", { type: "button", class: "ghost" }, "Load five example rows");
    const go = h("button", { type: "button", class: "ghost" }, "Predict example rows");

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
      try { rows = JSON.parse(rowsInput.value); } catch { throw new Error("Provide valid JSON or load the example rows."); }
      if (!Array.isArray(rows)) rows = [rows];
      if (!rows.length) throw new Error("Add at least one row.");
      const res = await api.predict(run.model_id, { rows, top_k: Number(topK.value) || 1, explain: explain.checked });
      clear(out).append(table([
        { key: "row_id", label: "Row", render: (p) => p.row_id ?? "–" },
        { key: "label", label: "Prediction" },
        { key: "confidence", label: "Model score", render: (p) => fmt.pct(p.confidence, 1) },
        { key: "top_k", label: "Other guesses", render: (p) => p.top_k.slice(1).map((c) => `${c.label} ${fmt.pct(c.probability, 1)}`).join(", ") || "–" },
        ...(explain.checked ? [{ key: "explanation", label: "Explanation", wrap: true }] : []),
      ], res.predictions, { caption: "Example predictions" }));
    }));
    return h("details", { class: "advanced-prediction" }, h("summary", {}, "Advanced · try individual predictions"),
      h("p", { class: "small muted" }, "These examples let you inspect model scores. If a language model is configured, asking for an explanation can use extra tokens outside the training run."),
      h("div", { class: "field" }, h("label", { for: rowsInput.id }, "Input rows (JSON)"), rowsInput),
      h("div", { class: "row" }, h("label", { for: topK.id }, "Guesses per row"), h("span", { class: "guess-count" }, topK),
        h("label", {}, explain, " Explain each prediction"), sample, go),
      out);
  }

  // ----- session log -----
  logCard() {
    const jsonBtn = h("button", { type: "button", class: "ghost" }, "Export JSON");
    const xmlBtn = h("button", { type: "button", class: "ghost" }, "Export XML");
    jsonBtn.addEventListener("click", () => exportJson(this.data.run, this.events));
    xmlBtn.addEventListener("click", () => exportXml(this.data.run, this.events));
    return h("section", { class: "card console-card", "aria-labelledby": "h-log" },
      h("div", { class: "card-head" }, h("h2", { id: "h-log" }, "Activity log"),
        h("div", { class: "row" }, h("label", {}, this.showSteps, " Show all steps"), jsonBtn, xmlBtn)),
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
      h("div", { class: "card-head" }, h("h2", { id: "h-reasoning" }, "Agent reasoning"),
        h("div", { class: "row" }, h("label", { for: "agent-filter", style: "margin:0" }, "Agent"), this.agentFilter)),
      h("p", { class: "small muted" },
        "What each agent looked at, what it decided, why, and what it rejected. ",
        "Source: “rules” = deterministic logic, “LLM” = model output (prompt and response included), ",
        "“metrics” = decided by measured scores."),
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
      const phase = PHASES.find(([p]) => p === e.phase)?.[1] ?? "";
      let group = list.querySelector(`[data-phase="${e.phase}"]`);
      if (!group) {
        group = h("div", { class: "phase-group", dataset: { phase: e.phase || "" } }, h("h3", {}, phase || "Other"));
        list.append(group);
      }
      group.append(decisionItem(d, e));
    }
    if (!list.firstChild) list.append(h("p", { class: "empty" }, "No decisions yet."));
    else list.querySelector(".empty")?.remove();
  }

  renderLog(full, fresh) {
    const list = this.logList;
    const items = full ? this.events : fresh;
    if (full) clear(list);
    for (const e of items) {
      if (e.type === "step" && !this.showSteps.checked) continue;
      const phase = PHASES.find(([p]) => p === e.phase)?.[1] ?? "";
      list.append(h("li", { class: e.type },
        h("span", { class: "t" }, fmt.time(e.ts)),
        h("span", { class: "k" }, e.type.replaceAll("_", " ")),
        h("span", {}, e.type === "phase_started" ? phase || e.message : `${phase ? `${phase}: ` : ""}${e.message}`)));
    }
    list.scrollTop = list.scrollHeight;
  }
}

function decisionItem(d, e) {
  const src = { rules: ["", "⚙", "rules"], llm: ["good", "✦", "LLM"], metrics: ["info", "▤", "metrics"] }[d.source] || ["", "", d.source];
  const inputs = Object.entries(d.inputs || {});
  return h("details", { class: "decision-item" },
    h("summary", {},
      h("span", { class: "d-agent" }, d.agent),
      h("span", { class: "d-title" }, d.title),
      h("span", { class: "d-decision" }, "→ ", d.decision),
      badge(...src),
      h("span", { class: "t muted small" }, fmt.time(e.ts))),
    h("div", { class: "d-body" },
      d.rationale?.length ? [h("h4", {}, "Why"), h("ul", {}, d.rationale.map((r) => h("li", {}, r)))] : null,
      d.alternatives?.length ? [h("h4", {}, "Considered and rejected"),
        h("ul", {}, d.alternatives.map((a) => h("li", {}, h("strong", {}, a.option), ": ", a.why_not)))] : null,
      inputs.length ? [h("h4", {}, "Inputs"), h("dl", { class: "kv" },
        inputs.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, typeof v === "object" ? JSON.stringify(v) : String(v))]))] : null,
      d.llm?.length ? [h("h4", {}, `LLM exchange${d.llm.length > 1 ? "s" : ""}`),
        d.llm.map((x, i) => h("details", { class: "llm" },
          h("summary", {}, `#${i + 1} ${x.model}${x.tokens ? ` · ${fmt.int(x.tokens)} tokens` : ""}`),
          h("h5", {}, "System"), h("pre", {}, x.system),
          h("h5", {}, "Prompt"), h("pre", {}, x.user),
          h("h5", {}, "Response"), h("pre", {}, x.response)))] : null,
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
    view.append(card("Something went wrong", h("p", { role: "alert" }, errorText(e))));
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

initTheme();
document.getElementById("refresh-runs").addEventListener("click", () => renderSidebar(current?.id));
window.addEventListener("hashchange", route);
renderAgents();
route();
