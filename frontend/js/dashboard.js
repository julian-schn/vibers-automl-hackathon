import { fmt, h, table } from "./dom.js";

const MODEL_NAMES = {
  dummy: "Most common class",
  decision_tree: "Decision tree",
  lightgbm: "LightGBM",
  lgbm: "LightGBM",
  logreg: "Logistic regression",
  extratrees: "Extra trees",
  catboost: "CatBoost",
  random_forest: "Random forest",
  extra_trees: "Extra trees",
  logistic_regression: "Logistic regression",
  hist_gradient_boosting: "Gradient boosting",
};

export function modelName(name) {
  return MODEL_NAMES[name] ?? name?.replaceAll("_", " ") ?? "Selected classifier";
}

export function scoredModels(experiments) {
  return [...experiments].sort((a, b) => b.macro_f1 - a.macro_f1);
}

export function referenceExperiment(experiments) {
  return scoredModels(experiments.filter((e) => e.kind === "baseline"))[0];
}

export function seconds(value) {
  if (!Number.isFinite(value)) return "—";
  return value >= 60 ? fmt.duration(value * 1000) : `${fmt.num(value, 1)} s`;
}

export function metric(label, value, note, id) {
  return h("div", { class: "tile" },
    h("span", { class: "label" }, label), h("strong", { class: "value", id }, value),
    h("span", { class: "small muted" }, note));
}

export function comparisonBars(experiments, reference) {
  const best = scoredModels(experiments.filter((e) => e.kind !== "baseline"))[0];
  const rows = scoredModels(experiments);
  return h("div", { class: "comparison", "aria-label": "Ranked model scores" }, rows.map((row) => {
    const baseline = row.kind === "baseline";
    const winner = row === best;
    const label = modelName(row.model || row.name);
    const description = winner ? "Best candidate" : baseline ? "Reference" : row.variant ? `${row.variant} setup` : "";
    return h("div", { class: `comparison-row ${winner ? "winner" : ""} ${baseline ? "reference" : ""}` },
      h("div", { class: "comparison-caption" },
        h("strong", {}, label), h("span", { class: "small muted" }, description)),
      h("div", { class: "comparison-track", "aria-hidden": "true" },
        h("span", { class: "comparison-fill", style: `width:${Math.max(0, Math.min(1, row.macro_f1)) * 100}%` }),
        reference != null ? h("i", { class: "comparison-marker", style: `left:${reference * 100}%` }) : null),
      h("strong", { class: "comparison-score" }, fmt.num(row.macro_f1, 3)),
      h("span", { class: "small muted comparison-time" }, seconds(row.seconds)));
  }));
}

export function detailTable(experiments) {
  return table([
    { key: "name", label: "Experiment" },
    { key: "variant", label: "Setup" },
    { key: "macro_f1", label: "Macro-F1", num: true, render: (e) => fmt.num(e.macro_f1, 3) },
    { key: "fold_macro_f1_std", label: "Fold variation", num: true, render: (e) => fmt.num(e.fold_macro_f1_std, 3) },
    { key: "balanced_accuracy", label: "Balanced accuracy", num: true, render: (e) => fmt.num(e.balanced_accuracy, 3) },
    { key: "weighted_f1", label: "Weighted-F1", num: true, render: (e) => fmt.num(e.weighted_f1, 3) },
    { key: "seconds", label: "Runtime", num: true, render: (e) => seconds(e.seconds) },
    { key: "tokens", label: "LLM tokens", num: true, render: (e) => fmt.int(e.tokens || 0) },
  ], experiments, { caption: "Detailed results for each experiment" });
}

export function plainResults({ evaluation, model, experiments, spec }) {
  const target = model?.target ?? spec?.target ?? "the target column";
  const named = model?.model_name ?? scoredModels(experiments.filter((e) => e.kind !== "baseline"))[0]?.model;
  const score = evaluation?.metrics?.macro_f1;
  const grouped = evaluation?.robustness?.metrics?.macro_f1;
  const main = named ? `${modelName(named)} is ready to predict ${target}.` : `Your model is ready to predict ${target}.`;
  return [
    main,
    score != null ? `It scored ${fmt.num(score, 3)} out of 1 in validation, giving every category equal weight.` : "",
    grouped != null && score - grouped > 0.05
      ? `On groups it had never seen, the score dropped to ${fmt.num(grouped, 3)}.` : "",
  ].filter(Boolean).join(" ");
}

export function previewTable(preview) {
  return table(preview.columns.map((key, index) => ({ key, label: index === 1 ? `Prediction · ${key}` : key })),
    preview.rows, { caption: "First predictions from the saved CSV" });
}
