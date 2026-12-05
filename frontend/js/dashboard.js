import { fmt, h, table } from "./dom.js";
import { t } from "./i18n.js";

// resolved per call so the names follow the current language
const MODEL_NAMES = () => ({
  dummy: t("model.dummy"),
  decision_tree: t("model.decision_tree"),
  lightgbm: "LightGBM",
  lgbm: "LightGBM",
  logreg: t("model.logistic_regression"),
  extratrees: t("model.extra_trees"),
  catboost: "CatBoost",
  random_forest: t("model.random_forest"),
  extra_trees: t("model.extra_trees"),
  logistic_regression: t("model.logistic_regression"),
  hist_gradient_boosting: t("model.gradient_boosting"),
});

export function modelName(name) {
  return MODEL_NAMES()[name] ?? name?.replaceAll("_", " ") ?? t("model.fallback");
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
  return h("div", { class: "comparison", "aria-label": t("dash.ranked_aria") }, rows.map((row) => {
    const baseline = row.kind === "baseline";
    const winner = row === best;
    const label = modelName(row.model || row.name);
    const description = winner ? t("dash.best") : baseline ? t("dash.reference") : row.variant ? t("dash.variant", { variant: row.variant }) : "";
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
    { key: "name", label: t("dash.col_experiment") },
    { key: "variant", label: t("dash.col_setup") },
    { key: "macro_f1", label: "Macro-F1", num: true, render: (e) => fmt.num(e.macro_f1, 3) },
    { key: "fold_macro_f1_std", label: t("dash.col_fold"), num: true, render: (e) => fmt.num(e.fold_macro_f1_std, 3) },
    { key: "balanced_accuracy", label: "Balanced accuracy", num: true, render: (e) => fmt.num(e.balanced_accuracy, 3) },
    { key: "weighted_f1", label: "Weighted-F1", num: true, render: (e) => fmt.num(e.weighted_f1, 3) },
    { key: "seconds", label: t("dash.col_runtime"), num: true, render: (e) => seconds(e.seconds) },
    { key: "tokens", label: t("dash.col_tokens"), num: true, render: (e) => fmt.int(e.tokens || 0) },
  ], experiments, { caption: t("dash.caption") });
}

export function plainResults({ evaluation, model, experiments, spec }) {
  const target = model?.target ?? spec?.target ?? t("dash.target_fallback");
  const named = model?.model_name ?? scoredModels(experiments.filter((e) => e.kind !== "baseline"))[0]?.model;
  const score = evaluation?.metrics?.macro_f1;
  const grouped = evaluation?.robustness?.metrics?.macro_f1;
  const main = named ? t("dash.ready_named", { model: modelName(named), target }) : t("dash.ready", { target });
  return [
    main,
    score != null ? t("dash.scored", { score: fmt.num(score, 3) }) : "",
    grouped != null && score - grouped > 0.05
      ? t("dash.grouped_drop", { score: fmt.num(grouped, 3) }) : "",
  ].filter(Boolean).join(" ");
}

export function previewTable(preview) {
  return table(preview.columns.map((key, index) => ({ key, label: index === 1 ? t("dash.prediction_col", { column: key }) : key })),
    preview.rows, { caption: t("dash.preview_caption") });
}
