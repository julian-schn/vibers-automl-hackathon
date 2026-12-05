// Simple view for non-technical users (#45): upload -> progress -> one clear result.
// Uses only the public API. All text goes through textContent (API data is untrusted).

const $ = (id) => document.getElementById(id);

const PHASES = [
  ["business_understanding", "Aufgabe verstehen", "Was soll vorhergesagt werden, welche Spalte ist die Antwort?"],
  ["data_understanding", "Daten prüfen", "Spalten, Lücken und Auffälligkeiten werden erfasst."],
  ["data_preparation", "Daten vorbereiten", "Daten werden aufbereitet und auf versteckte Hinweise auf die Antwort geprüft."],
  ["modeling", "Modelle trainieren und vergleichen", "Mehrere Verfahren werden ausprobiert, das beste gewinnt."],
  ["evaluation", "Ergebnis unabhängig prüfen", "Ein zweiter Prüfer rechnet alles nach und gibt frei."],
  ["deployment", "Modell bereitstellen", "Das fertige Modell wird gespeichert und angewendet."],
];

const pct = (v) => `${Math.round(v * 100)} %`;
const of100 = (v) => Math.round(v * 100);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c instanceof Node ? c : String(c));
  return node;
}

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not json */ }
    const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    err.status = res.status;
    throw err;
  }
  return res.json();
}
const optional = (path) => api("GET", path).catch((e) => (e.status === 404 || e.status === 409 ? null : Promise.reject(e)));

async function upload(file) {
  const fd = new FormData();
  fd.append("file", file);
  return api("POST", "/datasets", fd);
}

function setStep(n) {
  document.querySelectorAll(".steps li").forEach((li) => {
    const s = Number(li.dataset.step);
    li.classList.toggle("done", s < n);
    if (s === n) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
  });
  $("s-data").hidden = n !== 1;
  $("s-progress").hidden = n !== 2;
  $("s-result").hidden = n !== 3;
}

// ---------- step 1: start ----------
$("start-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const err = $("form-error");
  err.hidden = true;
  const train = $("train").files[0];
  if (!train) { err.textContent = "Bitte wählen Sie zuerst die Tabelle mit den bekannten Antworten."; err.hidden = false; $("train").focus(); return; }
  const btn = $("start");
  btn.disabled = true;
  btn.textContent = "Wird hochgeladen …";
  try {
    const tr = await upload(train);
    const testFile = $("test").files[0];
    const te = testFile ? await upload(testFile) : null;
    const run = await api("POST", "/runs", {
      dataset_id: tr.dataset_id,
      test_dataset_id: te ? te.dataset_id : null,
      prompt: $("prompt").value.trim() || "Sage die Antwortspalte für jede Zeile vorher.",
      budget_preset: document.querySelector("input[name=preset]:checked").value,
      auto_approve: true,
      docs: {},
    });
    location.hash = run.id;
    follow(run.id);
  } catch (e) {
    err.textContent = `Das hat nicht geklappt: ${e.message}`;
    err.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Training starten";
  }
});

$("again").addEventListener("click", () => {
  history.replaceState(null, "", location.pathname);
  $("start-form").reset();
  setStep(1);
  $("train").focus();
});

// ---------- step 2: progress ----------
let timer = null;

function renderPhases(run) {
  const list = $("phases");
  list.replaceChildren();
  const cur = PHASES.findIndex(([p]) => p === run.phase);
  PHASES.forEach(([key, title, text], i) => {
    const state = run.status === "completed" || i < cur ? "done" : i === cur ? "active" : "todo";
    const mark = state === "done" ? "✓" : state === "active" ? "●" : "○";
    const label = state === "done" ? "erledigt" : state === "active" ? "läuft gerade" : "kommt noch";
    list.append(el("li", { class: state, "aria-current": state === "active" ? "step" : null },
      el("span", { class: "mark", "aria-hidden": "true" }, mark),
      el("div", {}, el("strong", {}, title), el("span", { class: "visually-hidden" }, ` (${label})`),
        state === "active" ? el("p", { class: "muted" }, text) : null)));
  });
}

async function follow(runId) {
  clearInterval(timer);
  setStep(2);
  const started = Date.now();
  const tick = async () => {
    let run;
    try { run = await api("GET", `/runs/${runId}`); } catch { return; }
    renderPhases(run);
    const created = Date.parse(run.created_at) || started;
    const sec = Math.max(0, Math.round((Date.now() - created) / 1000));
    $("elapsed").textContent = `Läuft seit ${sec < 60 ? `${sec} Sekunden` : `${Math.floor(sec / 60)} Min. ${sec % 60} Sek.`}`;
    if (run.status === "completed" || run.status === "failed") {
      clearInterval(timer);
      loadRecent();
      showResult(run);
    }
  };
  await tick();
  timer = setInterval(tick, 2000);
}

// ---------- step 3: result ----------
function tile(label, value, note) {
  return el("div", { class: "tile" }, el("div", { class: "tile-label" }, label),
    el("div", { class: "tile-value" }, value), note ? el("p", { class: "tile-note" }, note) : null);
}

async function showResult(run) {
  setStep(3);
  const verdict = $("verdict");
  const tiles = $("tiles"), hardest = $("hardest"), downloads = $("downloads"), expert = $("expert-body");
  [verdict, tiles, hardest, downloads, expert].forEach((n) => n.replaceChildren());

  if (run.status === "failed") {
    verdict.className = "verdict bad";
    verdict.append(el("strong", {}, "Das Training ist leider abgebrochen."),
      el("p", {}, "Häufige Ursachen: Die Antwortspalte wurde nicht gefunden oder die Datei hat ein unerwartetes Format. ",
        "Nennen Sie die Antwortspalte im Satz „Was soll vorhergesagt werden?“ und versuchen Sie es erneut."),
      el("p", { class: "muted" }, `Technische Meldung: ${run.error || "–"}`));
    return;
  }

  const [ev, dec, spec] = await Promise.all([
    optional(`/runs/${run.id}/evaluation`), optional(`/runs/${run.id}/decision`), optional(`/runs/${run.id}/task-spec`)]);
  const m = ev?.metrics || run.best_metrics || {};
  const base = ev?.baseline || {};
  const go = dec ? dec.verdict === "go" : true;

  verdict.className = `verdict ${go ? "good" : "warn"}`;
  verdict.append(
    el("span", { class: "light", "aria-hidden": "true" }, go ? "✓" : "!"),
    el("div", {},
      el("strong", {}, go ? "Das Modell ist einsatzbereit." : "Einsetzbar, aber mit Vorsicht."),
      el("p", {}, go
        ? "Ein unabhängiger Prüfer hat das Ergebnis nachgerechnet und freigegeben."
        : `Der Prüfer hat Bedenken: ${dec?.reason || "siehe Details für Fachleute"}.`)));

  if (m.balanced_accuracy != null) {
    tiles.append(tile("Trefferquote", pct(m.balanced_accuracy),
      "So oft liegt das Modell richtig – im Schnitt über alle Kategorien, seltene zählen genauso viel wie häufige."));
  }
  if (ev?.fpr?.macro != null) {
    const per1000 = Math.max(0, Math.round(ev.fpr.macro * 1000));
    tiles.append(tile("Fehlalarme", `${per1000} von 1.000`,
      "So viele Fälle landen im Schnitt fälschlich in einer Kategorie, zu der sie nicht gehören."));
  }
  if (base.balanced_accuracy != null && m.balanced_accuracy != null) {
    const gain = of100(m.balanced_accuracy) - of100(base.balanced_accuracy);
    tiles.append(tile("Gegenüber einfacher Faustregel",
      gain > 0 ? `+${gain} Punkte` : gain === 0 ? "gleich gut" : `${gain} Punkte`,
      `Prozentpunkte mehr als eine einfache Regel (Entscheidungsbaum), die auf ${pct(base.balanced_accuracy)} käme.`));
  }

  const weak = ev?.weakest_classes || [];
  if (weak.length && Math.min(...weak.map((w) => w.recall)) >= 0.95) {
    hardest.append(el("h3", {}, "Alle Kategorien"),
      el("p", {}, "Jede Kategorie wird in mindestens 95 von 100 Fällen richtig erkannt. Es gibt keine auffälligen Schwachstellen."));
  } else if (weak.length) {
    hardest.append(el("h3", {}, "Hier ist das Modell am unsichersten"),
      el("ul", { class: "weak" }, weak.map((w) => el("li", {},
        el("strong", {}, w.label), ` – erkennt etwa ${Math.round(w.recall * 10)} von 10 Fällen richtig`,
        w.support < 30 ? el("span", { class: "muted" }, ` (nur ${w.support} Beispiele zum Lernen)`) : null))),
      el("p", { class: "muted" }, "Tipp: Für diese Kategorien lohnen sich mehr Beispiele oder eine kurze menschliche Kontrolle."));
  }

  const links = [];
  if (run.test_dataset_id) links.push(["Vorhersagen herunterladen (CSV)", `/runs/${run.id}/submission`, "primary"]);
  links.push(["Steckbrief des Modells", `/runs/${run.id}/model-card`, "secondary"]);
  links.push(["Modell-Paket für die IT (ZIP)", `/runs/${run.id}/project`, "secondary"]);
  downloads.append(el("h3", {}, "Herunterladen"),
    el("div", { class: "row" }, links.map(([t, href, cls]) => el("a", { class: `button ${cls}`, href, download: "" }, t))));

  const rows = [
    ["Vorhergesagte Spalte", spec?.target], ["Macro-F1", m.macro_f1?.toFixed(4)],
    ["Balanced Accuracy", m.balanced_accuracy?.toFixed(4)], ["Weighted-F1", m.weighted_f1?.toFixed(4)],
    ["Macro-FPR", ev?.fpr?.macro?.toFixed(4)], ["Baseline Macro-F1 (DecisionTree)", base.macro_f1?.toFixed(4)],
    ["Go / No-Go", dec ? `${dec.verdict} – ${dec.reason}` : null], ["Run-ID", run.id],
  ].filter(([, v]) => v != null);
  expert.append(el("dl", {}, rows.map(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
    el("a", { class: "link", href: `./#/runs/${run.id}` }, "Alle Details in der Experten-Ansicht öffnen"));
  $("h-result").focus?.();
}

// ---------- recent runs ----------
const STATUS = { completed: "fertig", failed: "abgebrochen", running: "läuft", queued: "wartet", awaiting_approval: "wartet auf Freigabe" };

async function loadRecent() {
  const list = $("recent");
  let runs = [];
  try { runs = await api("GET", "/runs"); } catch { /* server down: leave empty */ }
  list.replaceChildren();
  if (!runs.length) { list.append(el("li", { class: "muted" }, "Noch keine Trainings.")); return; }
  for (const r of runs.slice(0, 6)) {
    const when = new Date(r.created_at).toLocaleString("de-DE", { dateStyle: "short", timeStyle: "short" });
    const score = r.best_metrics?.balanced_accuracy != null ? ` · Trefferquote ${pct(r.best_metrics.balanced_accuracy)}` : "";
    const btn = el("button", { type: "button", class: "linklike" }, `${when} · ${STATUS[r.status] || r.status}${score}`);
    btn.addEventListener("click", () => { location.hash = r.id; follow(r.id); });
    list.append(el("li", { class: r.status }, btn, el("span", { class: "muted prompt" }, r.prompt)));
  }
}

// ---------- boot ----------
loadRecent();
const fromHash = location.hash.slice(1);
if (/^run_[a-z0-9]+$/.test(fromHash)) follow(fromHash); else setStep(1);
