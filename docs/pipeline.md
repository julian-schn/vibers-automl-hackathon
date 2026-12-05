# Pipeline – CRISP-DM × Multi-Agent-Workflow

> Arbeitsdokument des Teams. Stand: 2026-12-05, übertragen aus dem Live-Excalidraw
> ([Link im README](../README.md#team-links)) und ergänzt um die Beschlüsse nach dem Review.
> Änderungen bitte hier **und** im Excalidraw nachziehen.
> Offene Punkte sind als `- [ ]` markiert, Kommentare als `> 💬 Name: …`.

## Ziel (aus [case.md](../case.md))

Ein Multi-Agent-Workflow, der **jeden** Tabellen-Datensatz in einen validierten, lokal deploybaren
Klassifikator verwandelt – autonom, schnell, günstig, wiederverwendbar.

| Jury-Kriterium | Gewicht | Was es für die Pipeline heißt |
| --- | ---: | --- |
| Output & Modellqualität (Macro-F1, Balanced Acc., FPR) | 30 % | Seltene Klassen richtig behandeln, auf Macro-F1 optimieren, FPR ausweisen |
| Wiederverwendbarkeit & Autonomie | 25 % | Nichts Datensatz-Spezifisches im Code; Auto-Modus ohne User-Eingriff |
| Zuverlässigkeit & Laufzeit | 20 % | Deterministische Skripte, feste Seeds, Tests, harte Budget-Grenzen |
| Kosteneffizienz (Tokens, Compute) | 15 % | LLM nur an wenigen Entscheidungspunkten, Tokens werden gemessen |
| Pitch | 10 % | Artefakte + Experiment-Log + Token-Bilanz liefern die Belege |

**Grundprinzip:** Das LLM entscheidet, deterministischer Code rechnet. Agenten tauschen nur Dateien aus.

---

## Beschlüsse (2026-12-05)

Nach dem unabhängigen Review der Pipeline vom Team freigegeben (Muss + Sollte):

| # | Beschluss | Wo |
| --- | --- | --- |
| 1 | **CV:** `StratifiedKFold` (5 Folds, Seed 42) als Haupt-CV; gruppiert nach Wave nur als Robustheits-Check | Phase 2/3, [AGENTS.md](../AGENTS.md) |
| 3 | **Auto-Modus** als Standard: keine User-Bestätigung an den Gates, Unklares → `open_questions` | Gates |
| 5 | **Python-Orchestrator + 4 LLM-Agenten**, alles andere sind getestete Skripte (Werkzeuge) | [Architektur](#workflow-architektur) |
| 6 | **Modellwahl:** Opus 5.5 für schwere Entscheidungen, Haiku 5.5 für Routine | [Architektur](#workflow-architektur) |
| 7 | **Token-Tracking** pro Phase in `run_state.json` | [Architektur](#workflow-architektur) |
| 9 | **Generische Feature-Generatoren** statt Features von Hand | Phase 3 |
| 10 | **ID-Erkennung:** nur nahezu eindeutige Spalten sind IDs | Phase 2/3 |
| 11 | **LightGBM für seltene Klassen** konfigurieren | Phase 4 |
| 12 | **Macro-F1:** ein Gewichtsvektor auf OOF-Wahrscheinlichkeiten | Phase 4 |
| 13 | **Duplikate nicht zusammenführen** | Phase 2/3 |
| 15 | **Determinismus:** feste Optuna-Trials + Seed, max. 1 Rücksprung | Phase 4/5 |
| 16/17 | **Baseline = DecisionTree aus dem Brief** auf denselben Folds; G4 = „≥ Baseline“ | Phase 4, Gates |
| 20 | **Wiederverwendbarkeits-Test** auf synthetischem Datensatz + `load_wine` | Tests |
| 21/22 | **Phase 6** umsetzen + **False-Positive-Rate** je Klasse und macro | Phase 5/6 |
| 23 | **Ensemble** = OOF-Mittelwert der Top 2 statt Stacking | Phase 4 |
| 25–27 | **Gestrichen** aus dem Standardlauf: s. [Gestrichen / optional](#gestrichen--optional) | – |

Nicht übernommen: `--no-llm`-Modus (#8). Stattdessen nur ein Schema-Fallback (s. Architektur).

---

## Big Picture

```text
TRAINING (einmal / bei Retraining) – Python-Orchestrator + Agenten
Prompt/Use Case → 1 Requirements ─┐
CSV → Database ───────────────────┴→ 2 Profiling → 3 Data Prep → 4 Modeling → 5 Evaluation ─Go→ Tuned Model
                                                       ▲                          │                 │
                                                       └── ↺ No-Go (max. 1×) ─────┘                 ▼
INFERENCE (Konzept – nur Folie im Pitch, wird nicht gebaut)                                  Model Registry
Prompt → Router ◇ passendes Modell? ─Ja→ New Data → Schema-Check → predict() → Prediction + Confidence → NL Explanation
                  └─Nein→ 1 Requirements → TRAINING
```

## Workflow-Architektur

**Orchestrator = Python-Skript** (`run_pipeline.py`), eine Zustandsmaschine über `run_state.json`:
ruft die Phasen nacheinander auf, prüft die Gates, hält das Budget, schreibt Tokens und Laufzeit mit.
Ein Befehl für alles: `python run_pipeline.py --train data/train.csv --test data/test_features.csv --docs docs/`.

**LLM nur an 4 Stellen** (+ Doku), jede mit festem Aufruf-Limit und pydantic-geprüfter JSON-Ausgabe:

| Agent | Aufgabe | Modell | Warum |
| --- | --- | --- | --- |
| Requirements-Agent (P1) | `task_spec` aus Unterlagen + Spaltennamen | **Haiku 5.5** (`claude-haiku-5-5`) | Extraktion mit festem Schema, einfach |
| Feature-Agent (P3) | Feature-Hypothesen als JSON-Spezifikation aus `profile.json` | **Opus 5.5** (`claude-opus-5-5`) | größter Hebel auf Qualität |
| Experimenter-Agent (P4) | nächstes Experiment wählen, wenige Runden | **Opus 5.5** | Abwägung; Optuna macht die eigentliche Suche |
| Validator-Agent (P5) | Go/No-Go + Begründung, Leakage-Verdacht | **Opus 5.5** | kritische, unabhängige Entscheidung |
| Bericht / Model Card (P6) | Text aus fertigen Zahlen | **Haiku 5.5** | Routine |

Kein LLM: Orchestrator, Profiling, Folds, Pipeline-Bau, Training, Tuning, Metriken, Packaging.

- **Schema-Fallback:** Passt eine LLM-Antwort nicht ins pydantic-Schema → 1 Wiederholung, danach Standardwerte.
  Der Lauf bricht nie wegen des LLM ab.
- **Token-Tracking:** `usage` (Input-/Output-Tokens) jeder LLM-Antwort pro Phase in `run_state.json`;
  Summe + Kosten im Abschlussbericht und in der Model Card.
- **Kontext klein:** Das LLM sieht nie Rohdaten, nur `task_spec` / `profile.json` / Ergebnis-JSONs.

### Austauschbarkeit der Modelle

Alles ohne Code-Änderung, nur über Konfiguration:

- **LLM-Modelle** pro Agent in `config.yaml` (`llm: {requirements: claude-haiku-5-5, features: claude-opus-5-5, …}`);
  alle Aufrufe laufen über eine Funktion `call_llm()`, damit auch andere Anbieter (z. B. via OpenCode) möglich sind.
- **ML-Modelle** in `model_catalog.yaml` (eine Zeile pro Modell: Klasse, Kosten, Erklärbarkeit, …).
  Standard: Der Workflow wählt automatisch (Vorfilter + Screening). Manuell: Modell hinzufügen = Zeile ergänzen;
  erzwingen / ausschließen per Prompt oder `config.yaml` (z. B. `models: {only: [lightgbm]}`).

## Artefakt-Kette (Verträge zwischen den Phasen)

| Phase | Wer | Input | Output |
| --- | --- | --- | --- |
| 1 Business Understanding | Requirements-Agent | Prompt, Unterlagen, Spaltennamen | `task_spec.yaml` |
| 2 Data Understanding | Profiler (Skript) | `task_spec.yaml`, Rohdaten | `profile.json`, `schema.py` |
| 3 Data Preparation | Feature-Agent + Skripte | `profile.json`, `task_spec.yaml` | `pipeline.yaml`, `feature_set.json`, `folds.json` |
| 4 Modeling | Experimenter-Agent + Skripte | Phase-3-Outputs + `task_spec` + `profile` | `experiments.jsonl`, `best_model.yaml`, `oof_predictions` |
| 5 Evaluation | Validator-Agent (unabhängig) | Phase-4-Outputs, Code, `task_spec` | `evaluation_report.md`, `leakage_audit.json`, `decision.json` |
| 6 Deployment | Packager (Skript) + Haiku für Doku | `best_model.yaml`, `pipeline.yaml`, `schema.py` | Python-Projekt, `predict`-CLI, `submission.csv`, `model_card.md` |

## Gates

Alle Gates laufen im **Auto-Modus** ohne User-Bestätigung.

| Gate | Übergang | Bedingung | Prüft |
| --- | --- | --- | --- |
| G1 | 1 → 2 | `task_spec` vollständig + schema-valide (Ziel, Metrik, Output, Budget) | Orchestrator |
| G2 | 2 → 3 | `profile.json` vollständig, Typen + CV-Strategie gesetzt | Orchestrator |
| G3 | 3 → 4 | Pipeline läuft, fit nur im Fold, Target ∉ X, feste Tests grün | Orchestrator (pytest) |
| G4 | 4 → 5 | bestes Modell **≥ DecisionTree-Baseline auf denselben Folds** | Orchestrator |
| G5 | 5 → 6 | Validator Go (kein Leakage, Format ok, Kriterium erreicht); No-Go → **max. 1** Rücksprung | Validator-Agent |

---

## Phase 1 · Business Understanding — Requirements-Agent (Haiku 5.5)

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Aufgabe aufnehmen | Use Case in natürlicher Sprache | LLM |
| 2 | Unterlagen lesen | README, Brief, Data Dictionary + nur Kopfzeile der CSV (Spaltennamen, keine Werte) | Datei-Reader · `pd.read_csv(nrows=0)` |
| 3 | Problem einordnen | Task-Typ, Zielspalte, ID-Spalte, Metrik, Baseline, Output-Format | LLM + Regeln |
| 4 | Rahmenbedingungen | Budget (Zeit, Tokens), Hardware, Erklärbarkeit | Defaults in `config` |
| 5 | Modell-Vorfilter *(harte Constraints)* | Modelle streichen, die Vorgaben verletzen: Task-Typ, Erklärbarkeit, nur CPU, Modellgröße / Latenz, Wahrscheinlichkeiten nötig | Regeln gegen `model_catalog.yaml` |

**Output:** `task_spec.yaml` — `task_type · target · id_column · metric{primary, secondary} · success_criterion · baseline · output{format, columns, proba} · budget{time, tokens, hardware} · explainability · candidate_models (mit Begründung) · open_questions`
LLM sieht nur Unterlagen + Spaltennamen, keine Datenwerte. ✅ **G1**

- [ ] Excalidraw: Rahmen von Phase 1 heißt noch „Profiler-Agent“ → „Requirements-Agent“; Schritte wie hier nummerieren.

## Phase 2 · Data Understanding — Profiler (Skript)

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 0 | Scope *(schlank)* | Größe vs. Zeit- und Speicherbudget (aus `task_spec.budget`) → volle Daten oder stratifizierte Stichprobe; seltene Klassen bleiben vollständig | pandas `memory_usage` · Regel |
| 1 | Beschreiben | Typen, Fehlwerte, Kardinalität; **Rollen**: ID nur bei nahezu eindeutigen Werten (`nunique ≈ Zeilen`) oder laut Doku | pandas (`dtypes`, `isna`, `nunique`, `to_datetime(errors="coerce")`) |
| 2 | Ziel analysieren | Klassenanteile → Imbalance, Metrik-Empfehlung | pandas `value_counts(normalize=True)` |
| 3 | Ballast finden | konstante und identische Spalten, exakte Duplikat-Zeilen – **nur markieren, nicht entfernen** | pandas (`nunique`, `hash_pandas_object`) |
| 4 | Signal messen | Mutual Information je Feature → Rangliste (ohne Modell-CV) | sklearn `mutual_info_classif` |
| 5 | Qualität prüfen | Fehlwert-Muster, Leakage-Verdacht (Feature ≈ Target), Train/Test-Überlappung von Kategorien | pandas |
| 6 | CV-Strategie | **Default `StratifiedKFold`**. Gruppiert nur, wenn die Testdaten neue Gruppen enthalten (Overlap-Check); zeitlich nur bei echter Zeitreihe | Regel im Skript |
| 7 | Festhalten | `profile.json` (≤ ~4k Tokens, Top-N-Spalten) · `schema.py` für Phase 6 | json · pandera |

**Output:** `profile.json` — `scope · columns{type, missing, cardinality, role} · target{dist, imbalance, metric_reco} · drop_candidates · duplicates · signal_ranking · quality · cv_strategy · hypotheses`; dazu `schema.py`. ✅ **G2**

## Phase 3 · Data Preparation — Feature-Agent (Opus 5.5) + Skripte

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Input lesen + Folds | `profile.json` + `task_spec` laden, `folds.json` nach `cv_strategy` aus `profile.json` (bei uns `StratifiedKFold`, 5 Folds, Seed 42) | pydantic · sklearn |
| 2 | Bereinigen *(ohne Target)* | echte IDs + konstante Spalten raus, Typen casten + verkleinern; **Duplikate bleiben** (gleiche Gewichtung wie im Test) | pandas · feature-engine |
| 3 | Feature-Generatoren *(ohne Target)* | **generisch** für jeden Datensatz: alle paarweisen Datumsdifferenzen, Fehlt-Flags je Spalte mit Fehlwerten, Sonderwert-Flags (z. B. `2099-12-31`), Gleichheits-Flags für Spalten mit gleichem Wertevorrat, Frequency-Encoding | getestete Generator-Funktionen |
| 3b | LLM-Hypothesen | Feature-Agent liefert nur eine **JSON-Spezifikation** (z. B. `date_diff(a,b)`, `eq_flag(a,b)`), die getesteter Code ausführt; je per Ablation geprüft | Opus 5.5 · pydantic |
| 4 | Fehlwerte + Encoding *(pro Fold)* | Bäume: Kategorien + NaN nativ · Linear: `SimpleImputer(add_indicator)`, OneHot / `TargetEncoder`, Scaler | sklearn |
| 5 | Pipeline bauen + testen | 2 Varianten (`tree` / `linear`), feste Leakage- und Unit-Tests | sklearn `Pipeline`, `ColumnTransformer` · pytest |

**Immer vs. bedingt:** Schritte 1, 2, 5 laufen immer. Schritt 3: jeder Generator nur, wenn passende Spalten existieren
(z. B. Datumsdifferenzen erst ab 2 Datumsspalten). 3b: ein LLM-Aufruf, behalten wird nur, was in der Ablation besser ist.
Schritt 4: hängt vom Modell ab – Bäume brauchen fast nichts, Imputer/Encoder nur für die lineare Variante.

**Output:** `pipeline.yaml` (unfitted) · `feature_set.json` (Features + Herkunft + Ablation) · `folds.json`.
Ohne Target: einmal anwenden · mit Target / gelernt: pro Fold fitten. ✅ **G3**

## Phase 4 · Modeling — Experimenter-Agent (Opus 5.5) + Skripte

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Input lesen + Testdesign | Phase-3-Outputs + Metrik / Budget + Imbalance, Seed 42 | pydantic · `make_scorer` |
| 2 | Baselines | Dummy + **DecisionTree wie im Brief**, auf denselben Folds → Untergrenze für G4 | `DummyClassifier`, `DecisionTreeClassifier`, `cross_validate` |
| 3 | Kandidaten screenen | Portfolio aus `candidate_models` mit Defaults, billig → teuer; Top 2 ins Tuning | sklearn · lightgbm · catboost |
| 4 | Seltene Klassen | `class_weight` balanced / sqrt-balanced; LightGBM `min_child_samples` ≈ 5 (statt 20); hochkardinale Kategorien nativ (`cat_smooth`) oder OOF-Target-Encoding | lightgbm · `compute_sample_weight` |
| 5 | Tuning | **feste `n_trials` + Seed** (reproduzierbar), `timeout` nur als Notbremse; Optuna-Pruning; parallel pro Trial `n_jobs=1` | optuna (TPE) · LightGBM `deterministic=True` |
| 6 | Auf Macro-F1 optimieren | **ein Gewichtsvektor** auf die OOF-Wahrscheinlichkeiten (Klassen-Skalierung, Koordinatenabstieg), auf anderen Folds bestätigt – keine Einzelschwellen, keine Kalibrierung | numpy · `scipy.optimize` |
| 7 | Ensemble + Auswahl | **OOF-Mittelwert der Top 2**, nur wenn besser; Auswahl nach CV mean ± σ + Laufzeit | numpy |

> 💬 Team (Excalidraw): „Muss ja nicht alle Möglichen, nur die, die Sinn machen!“

**Modellauswahl (Best Practice, angelehnt an AutoGluon / FLAML):**

1. **Kleines festes Portfolio**, nach Kosten sortiert, in `model_catalog.yaml` mit Eigenschaften
   (erklärbar, CPU, kann Kategorien, kann Klassengewichte, Speed):

   | Modell | Rolle |
   | --- | --- |
   | `LogisticRegression` | einfach + erklärbar (günstig) |
   | `LightGBM` | Standard für Tabellendaten – **wird nie weggefiltert**, außer der User verlangt explizit ein anderes Modell |
   | `CatBoost` | stark bei hochkardinalen Kategorien; Laufzeit bei vielen Klassen messen |
   | `ExtraTrees` | robust, bringt Vielfalt fürs Ensemble |

2. **Vorfilter nur nach harten Constraints aus dem Prompt** (Phase 1, Schritt 5).
3. **Daten entscheiden empirisch, nicht per Regel:** verbleibende Kandidaten kurz screenen, der Score entscheidet.
4. Nicht im Portfolio (für Tabellendaten selten besser, teuer): SVM, kNN, Naive Bayes, neuronale Netze.

**Output:** `experiments.jsonl` (jede Zeile: Konfig, Scores je Fold, Laufzeit, Tokens) · `best_model.yaml` · `oof_predictions`.
Gleiche Folds für alle · Seed fix · Budget hart · noch kein Fit auf Gesamtdaten. ✅ **G4**

## Phase 5 · Evaluation — Validator-Agent (Opus 5.5, unabhängig)

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Input lesen (unabhängig) | Artefakte + Code + Erfolgskriterium – nicht die Meinung des Experimenters | pydantic |
| 2 | Metriken nachrechnen | Macro-F1, Balanced Acc., Weighted-F1 auf OOF, mean ± σ über Folds, Abstand zur DT-Baseline; **FPR je Klasse + macro** (FP / (FP + TN)) im eigenen Wrapper | `baseline/evaluate.py` (unverändert) · sklearn.metrics |
| 3 | Fehleranalyse | Konfusionsmatrix, F1 je Klasse, schwächste Klassen | `confusion_matrix`, `classification_report` |
| 4 | Leakage-Audit | feste Leakage-Tests, verdächtig hohe Feature-Importance, Code-Review der Feature-Spezifikation | pytest · LLM-Review |
| 5 | Robustheit | Streuung über Folds; gruppierte CV (nach Wave) als Gegenprobe | sklearn |
| 6 | Gegen Erfolgskriterium prüfen | Ziel erreicht? Laufzeit + Token-Budget eingehalten? | Regeln im Orchestrator |
| 7 | Entscheidung | Go → Phase 6 · No-Go → Rücksprung-Phase (max. 1×), sonst bestes bisheriges Modell ausliefern | LLM · `run_state.json` |

**Output:** `evaluation_report.md` · `leakage_audit.json` · `decision.json` (Go / No-Go + Begründung + Rücksprung-Phase). ✅ **G5**

## Phase 6 · Deployment — Packager (Skript) + Haiku 5.5 für Doku

- [ ] Im Excalidraw noch leer → diese Tabelle übertragen.

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Finales Training | beste Pipeline + Modell (+ Gewichtsvektor) auf allen Trainingsdaten fitten | sklearn · lightgbm · `joblib` |
| 2 | Projekt generieren | sauberes Python-Projekt aus Template: `src/`, `predict`-CLI, `requirements.txt` (gepinnt) | Template · `argparse` |
| 3 | Input-Check | neue Daten gegen `schema.py` prüfen | pandera |
| 4 | Vorhersagen | `submission.csv` + Format-Check (Zeilenzahl, alle IDs, Spalten) | pandas |
| 5 | Tests | 3–5 **feste** pytest-Tests im Template (Smoke, Schema, Format, Reproduzierbarkeit) – nicht pro Lauf generiert | pytest |
| 6 | Doku | `model_card.md`: Scores inkl. FPR, Laufzeit, Tokens + Kosten, Grenzen | Haiku 5.5 + Template |

Reproduzierbarkeit in frischer venv: einmal manuell prüfen, nicht in jedem Lauf.

---

## Tests über die ganze Pipeline

- [ ] **Wiederverwendbarkeit belegen:** pytest lässt die komplette Pipeline (ohne Netzwerk) laufen auf
  1. einem synthetischen Datensatz (`make_classification` + eingestreute Kategorien, Datumsspalten, Fehlwerte, eine konstante Spalte, Imbalance),
  2. `sklearn.datasets.load_wine`.

  Erwartung: läuft durch, valide Submission, Score > Dummy. Stärkster Beleg für die 25 %.

## Daten-Fakten, die die Entscheidungen begründen (Case 3)

- `CONTACT_09` = 66,8 %; 11 von 16 Klassen < 1 % (29–406 Zeilen).
- Mehrheitsklasse je `assortment_wave_id` = 92,3 % Accuracy; Wave + `distributor_id` zusammen zu 97,1 % „rein“.
- Alle Test-Waves kommen im Train vor; `CONTACT_01` und `CONTACT_04` liegen je komplett in einer Wave → gruppierte CV würde sie nie lernen → Beschluss #1.
- 18,0 % der Testzeilen kommen exakt so im Train vor; nur 2 Duplikat-Gruppen haben widersprüchliche Labels → Beschluss #13.
- `wave_order_qty` = `units_per_pack` in 100 % der Zeilen (redundant); `total_replenishment_qty` weicht in 0,6 % ab.
- Details: [data_overview.md](../reports/data/data_overview.md)

## Umsetzungs-Backlog (Muss + Sollte)

- [ ] `run_pipeline.py` (Orchestrator, `run_state.json`, Token-Tracking, Gates, Schema-Fallback)
- [ ] Profiler-Skript → `profile.json` (inkl. ID-Regel, CV-Regel, Duplikate markieren)
- [ ] Feature-Generatoren + Ausführung der JSON-Spezifikation + Tests
- [ ] Modeling-Skripte: Baselines (Dummy + DT), Screening, LightGBM-Defaults für seltene Klassen, Optuna, Gewichtsvektor, Ensemble
- [ ] Validator-Wrapper inkl. FPR + `decision.json`
- [ ] Packager + Projekt-Template + feste Tests
- [ ] 4 Agent-Prompts mit pydantic-Schemas (Requirements, Feature, Experimenter, Validator)
- [ ] Wiederverwendbarkeits-Test (synthetisch + `load_wine`)
- [ ] Excalidraw an dieses Dokument angleichen

## Optional (nur wenn Zeit übrig ist)

- [ ] Modi Einfach/Pro + Presets (`fast` / `balanced` / `best`) per `config.yaml`
- [ ] Exakter Abgleich: Testzeilen mit exaktem Train-Treffer → Train-Label (per OOF validieren)
- [ ] Parallelisierung über joblib (Folds, Kandidaten); weniger Artefakte + Cache über Input-Hash
- [ ] CatBoost-Laufzeit messen, dann behalten oder streichen

## Gestrichen / optional

Nicht im Standardlauf (Laufzeit, Kosten, Fokus):

- Feature Selection / `RFECV`, Target-Shuffle-Test (`permutation_test_score`), SHAP, Kalibrierungskurven,
  skrub-Report / `data_report.html`, 1-Feature-Modelle, Cramér's V, Wilcoxon-Test (bei 5 Folds nie signifikant)
- Stacking / Voting (ersetzt durch OOF-Mittelwert)
- Inference-Teil (Router, Model Registry, NL Explanation): nur als Konzept-Folie im Pitch
- Frontend: nur CLI; Streamlit höchstens am Ende für die Demo
- `--no-llm`-Modus

## Offene Entscheidungen

- [ ] Orchestrierung: Claude Code (Skills + Subagenten), Claude Agent SDK oder OpenCode (laut `case.md` bereitgestellt)?
- [ ] Aufgabenverteilung im Team: Skripte · Agenten/Prompts · Orchestrator · Pitch
