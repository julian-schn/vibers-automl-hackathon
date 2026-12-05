# Pipeline – CRISP-DM × Multi-Agent-Workflow

> Arbeitsdokument des Teams. Stand: 2026-12-05, übertragen aus dem Live-Excalidraw
> ([Link im README](../README.md#team-links)). Änderungen bitte hier **und** im Excalidraw nachziehen.
> Offene Punkte sind als `- [ ]` markiert, Kommentare als `> 💬 Name: …`.

## Ziel (aus [case.md](../case.md))

Ein Multi-Agent-Workflow, der **jeden** Tabellen-Datensatz in einen validierten, lokal deploybaren
Klassifikator verwandelt – autonom, schnell, günstig, wiederverwendbar.

| Jury-Kriterium | Gewicht | Was es für die Pipeline heißt |
| --- | ---: | --- |
| Output & Modellqualität (Macro-F1, Balanced Acc., FPR) | 30 % | Phase 4–5: Imbalance-Strategie, Optimierung auf Macro-F1 |
| Wiederverwendbarkeit & Autonomie | 25 % | Nichts Datensatz-Spezifisches im Code; möglichst wenig User-Eingriffe |
| Zuverlässigkeit & Laufzeit | 20 % | Deterministische Skripte, feste Seeds, Tests, Budget-Limits |
| Kosteneffizienz (Tokens, Compute) | 15 % | LLM sieht nur kleine JSON-Zusammenfassungen, nie Rohdaten |
| Pitch | 10 % | Artefakte + Experiment-Log liefern die Belege |

**Grundprinzip:** Das LLM entscheidet, deterministischer Code rechnet. Agenten tauschen nur Dateien aus.

---

## Big Picture

```text
TRAINING (einmal / bei Retraining) – Orchestrator + Agenten
Prompt/Use Case → 1 Requirements ─┐
CSV → Database ───────────────────┴→ 2 Profiling → 3 Data Prep → 4 Modeling → 5 Evaluation ─Go→ Tuned Model
                                                       ▲                          │                 │
                                                       └──── ↺ No-Go (zurück) ────┘                 ▼
INFERENCE (jede Anfrage)                                                                     Model Registry
Prompt → Router ◇ passendes Modell? ─Ja→ New Data → Schema-Check → predict() → Prediction + Confidence → NL Explanation
                  └─Nein→ 1 Requirements → TRAINING
```

## Artefakt-Kette (Verträge zwischen den Agenten)

| Phase | Agent | Input | Output |
| --- | --- | --- | --- |
| 1 Business Understanding | Requirements-Agent | Prompt, Unterlagen, Spaltennamen | `task_spec.yaml` |
| 2 Data Understanding | Profiler-Agent | `task_spec.yaml`, Rohdaten (nur via Skript) | `profile.json`, `data_report.html`, `schema.py` |
| 3 Data Preparation | Feature-Agent | `profile.json`, `task_spec.yaml` | `pipeline.yaml`, `feature_set.json`, `folds.json` |
| 4 Modeling | Experimenter-Agent | Phase-3-Outputs + `task_spec` (Metrik, Baseline, Budget) + `profile` (Imbalance) | `experiments.jsonl`, `best_model.yaml`, `oof_predictions` |
| 5 Evaluation | Validator-Agent (unabhängig) | Phase-4-Outputs, Code, `task_spec` | `evaluation_report.md`, `leakage_audit.json`, `decision.json` |
| 6 Deployment | Packager-Agent | `best_model.yaml`, `pipeline.yaml`, `schema.py` | Python-Projekt, `predict`-CLI, `submission.csv`, `model_card.md` |

Der **Orchestrator** vergibt die Aufträge, gibt jedem Agenten genau die Dateien, die er braucht,
prüft die Gates und hält das Budget (Zeit, Runden, Tokens). Zustand in `run_state.json`.

## Gates

| Gate | Übergang | Bedingung | Prüft |
| --- | --- | --- | --- |
| G1 | 1 → 2 | `task_spec` vollständig (Ziel, Metrik, Output, Budget) | User (bzw. Auto-Modus, s. Potenziale) |
| G2 | 2 → 3 | `profile.json` vollständig, Typen + CV-Strategie stimmen | User (bzw. Auto-Modus) |
| G3 | 3 → 4 | Pipeline läuft, fit nur im Fold, Target ∉ X, Tests grün | automatisch |
| G4 | 4 → 5 | bestes Modell > Baseline + 2σ | automatisch |
| G5 | 5 → 6 | Validator Go (kein Leakage, Format ok, Kriterium erreicht) | Validator (+ User) |

---

## Phase 1 · Business Understanding — Requirements-Agent

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Aufgabe aufnehmen | User beschreibt den Use Case in natürlicher Sprache | LLM |
| 2 | Unterlagen lesen | README, Brief, Data Dictionary + nur Spaltennamen der Daten | Datei-Reader · `pd.read_csv(nrows=0)` |
| 3 | Problem einordnen | Task-Typ, Zielspalte, ID-Spalte | LLM + Regeln |
| 5 | Rahmenbedingungen | Budget (Zeit, Tokens), Hardware, Erklärbarkeit | Defaults in `config` |
| 5b | Modell-Vorfilter *(harte Constraints)* | Modelle aus dem Portfolio streichen, die Vorgaben verletzen: Task-Typ, Erklärbarkeit, nur CPU, Modellgröße / Latenz, Wahrscheinlichkeiten nötig | Regeln gegen `model_catalog.yaml` |

**Output:** `task_spec.yaml` — `task_type · target · id_column · metric{primary, secondary} · success_criterion · baseline · output{format, columns, proba} · budget{time, tokens, hardware} · explainability · candidate_models (nach Constraint-Filter, mit Begründung) · open_questions`
LLM sieht nur Unterlagen + Spaltennamen, keine Datenwerte. ✅ **G1**

- [ ] Schritte 4 (Erfolg messbar machen: Metrik, Baseline), 6 (Output klären) und 7 (Bestätigen + festhalten) wurden im Excalidraw entfernt – der Output enthält aber `metric`, `baseline`, `output`. Wieder aufnehmen oder Output kürzen?
- [ ] Im Excalidraw heißt der Rahmen von Phase 1 noch „Profiler-Agent“ → „Requirements-Agent“.

## Phase 2 · Data Understanding — Profiler-Agent

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 0 | Scope *(schlank)* | Größe (Zeilen × Spalten, Speicher) vs. Budget → volle Daten oder stratifizierte Stichprobe; seltene Klassen bleiben vollständig | pandas `memory_usage` · Regel im Skript |
| 1 | Beschreiben | Typen erkennen, Fehlwerte, Kardinalität | pandas (`dtypes`, `isna`, `nunique`, `describe`, `to_datetime(errors="coerce")`) |
| 2 | Ziel analysieren | Klassenanteile / Verteilung → Metrik-Empfehlung | pandas (`value_counts(normalize=True)`, `skew`) |
| 3 | Ballast finden | konstante, doppelte, hoch korrelierte Spalten (nur markieren) | pandas · sklearn (`hash_pandas_object`, `VarianceThreshold`, Korrelation / Cramér's V) |
| 4 | Signal messen | Mutual Information, 1-Feature-Modelle → Rangliste | sklearn (`mutual_info_classif`, DecisionTree je Feature + CV) |
| 5 | Qualität prüfen | Fehlwert-Muster, Ausreißer, Leakage-Verdacht, Train/Test-Drift (AUC ≈ 0,5?) | pandas · lightgbm (Train-vs-Test-Klassifikator) |
| 6 | CV-Strategie | Gruppen / Zeitbezug? → stratifiziert, gruppiert oder zeitlich | Regeln im Skript |
| 7 | Festhalten | `profile.json` (Agenten) · Report (Menschen) · Schema (Phase 6) | skrub · pandera |

**Output:** `profile.json` — `scope{rows, cols, memory_mb, sample_frac}` · `columns{type, missing, cardinality, role} · target{dist, imbalance, metric_reco} · drop_or_merge · signal_ranking · quality{leakage, drift_auc, duplicates} · cv_strategy · agent_decisions · hypotheses`; dazu `data_report.html` (optional) und `schema.py` (pandera).
LLM sieht nur `profile.json`, nie Rohdaten. ✅ **G2**

**Pflicht vs. Agent wählt:** Schritte 0, 1, 2, 3 (konstant/doppelt), 7 laufen immer; 4, 5, 6, Korrelation und Report wählt der Agent – mit Begründung in `agent_decisions`.

## Phase 3 · Data Preparation — Feature-Agent

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Input lesen + Folds | `profile.json` + `task_spec` laden, `folds.json` aus `cv_strategy` erzeugen | json · pydantic · `Stratified(Group)KFold` |
| 2 | Bereinigen *(ohne Target)* | IDs / konstante Spalten früh raus, Duplikate zusammenführen, Typen casten + verkleinern (`int64`→`int32`, Text→`category`) | pandas (`astype`, `to_numeric(downcast=…)`) · feature-engine |
| 3 | Feature Engineering *(ohne Target)* | Datumsabstände, Verhältnisse, Flags aus Hypothesen – je per Ablation geprüft | pandas · `FunctionTransformer` |
| 4 | Fehlwerte + Encoding *(pro Fold)* | modellabhängig: Baum-Variante schlank, Linear-Variante vollständig | Bäume: nativ · Linear: `SimpleImputer(add_indicator)`, OneHot, `TargetEncoder`, Scaler |
| 5 | Feature Selection *(optional, pro Fold)* | als Experiment mit/ohne – nur über Folds stabile Features | `VarianceThreshold`, `SelectKBest(MI)`, `permutation_importance`, `RFECV` (nur mit Budget) |
| 6 | Pipeline bauen + testen | 2 Pipeline-Varianten, Leakage-Test, Unit-Tests | sklearn `Pipeline`, `ColumnTransformer` · pytest |

**Output:** `pipeline.yaml` (unfitted, Varianten `tree` / `linear`) · `feature_set.json` (Features + Herkunft + Ablation) · `folds.json` · `feature_report.md` (optional).
Ohne Target: einmal anwenden · mit Target / gelernt: pro Fold fitten. ✅ **G3**

## Phase 4 · Modeling — Experimenter-Agent

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Input lesen + Testdesign | Phase-3-Outputs + Metrik / Baseline / Budget + Imbalance | json · pydantic · `make_scorer`, Seed fix |
| 2 | Baselines | Dummy + einfaches Modell auf denselben Folds → Untergrenze | `DummyClassifier`, `LogisticRegression`, `cross_validate` |
| 3 | Kandidaten screenen | Portfolio aus `candidate_models` mit Defaults, billig → teuer, kurze CV (Successive Halving); Top 2 ins Tuning. Einzige Daten-Regel: sehr große Daten / knappes Budget → nur LightGBM | sklearn · lightgbm · catboost |
| 4 | Imbalance-Strategie | Klassengewichte / Sample-Weights, Resampling nur im Fold | `class_weight`, `compute_sample_weight` · imbalanced-learn |
| 5 | Tuning (Experiment-Schleife) | Idee → Run → Messen → Behalten/Verwerfen, Early Stopping, Budget | optuna (TPE, Pruning, `n_trials` + `timeout` aus Budget); bei großen Daten Successive Halving (erst Teilmenge, nur Beste auf allen Daten) |
| 6 | Auf Zielmetrik optimieren | Schwellen / Klassengewichte auf OOF-Wahrscheinlichkeiten, Kalibrierung | `scipy.optimize` · `CalibratedClassifierCV` |
| 7 | Ensemble + Auswahl | Top-Modelle mitteln / stacken, bestes nach CV mean ± σ + Laufzeit | `VotingClassifier`, `StackingClassifier`, OOF-Mittelung |

> 💬 Team (Excalidraw): „Muss ja nicht alle Möglichen, nur die, die Sinn machen!“

**Modellauswahl (Best Practice, angelehnt an AutoGluon / FLAML):**

1. **Kleines festes Portfolio**, nach Kosten sortiert, in `model_catalog.yaml` mit Eigenschaften
   (erklärbar, CPU, kann Kategorien, kann Klassengewichte, Speed):

   | Modell | Rolle |
   | --- | --- |
   | `LogisticRegression` | Baseline + erklärbar (günstig) |
   | `LightGBM` | Standard für Tabellendaten – **wird nie weggefiltert**, außer der User verlangt explizit ein anderes Modell |
   | `CatBoost` | stark bei Kategorien mit hoher Kardinalität |
   | `ExtraTrees` | robust, bringt Vielfalt fürs Ensemble |

2. **Vorfilter nur nach harten Constraints aus dem Prompt** (Phase 1, Schritt 5b) – z. B. Erklärbarkeit gefordert, nur CPU, kleines Modell.
3. **Daten entscheiden empirisch, nicht per Regel:** alle verbleibenden Kandidaten kurz screenen, der Score entscheidet. Regeln können danebenliegen, ein Screening nicht.
4. Nicht im Portfolio (für Tabellendaten selten besser, teuer): SVM, kNN, Naive Bayes, neuronale Netze.

Für Case 3 erwartet: LightGBM + CatBoost im Tuning, LogReg als Baseline.

**Output:** `experiments.jsonl` · `best_model.yaml` · `oof_predictions` · `model_report.md` (optional).
Gleiche Folds für alle · Seed fix · Budget hart · noch kein Fit auf Gesamtdaten. ✅ **G4**

## Phase 5 · Evaluation — Validator-Agent (unabhängig)

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Input lesen (unabhängig) | Artefakte + Code + Erfolgskriterium – nicht die Meinung des Experimenters | json · pydantic |
| 2 | Metriken nachrechnen | offizielle Metrik auf OOF, mean ± σ, gepaarter Vergleich mit Baseline | `baseline/evaluate.py` · sklearn.metrics · `scipy.stats.wilcoxon` |
| 3 | Fehleranalyse | Konfusionsmatrix, Metrik je Klasse / Segment, größte Fehler | `confusion_matrix`, `classification_report` · pandas |
| 4 | Leakage-Audit | Code-Review, Target-Shuffle-Test, verdächtige Feature-Importance | pytest · `permutation_test_score` · LLM-Review |
| 5 | Robustheit + Erklärbarkeit | Streuung über Folds / Seeds, Kalibrierung, plausible Treiber? | shap · `permutation_importance` · `calibration_curve` |
| 6 | Gegen Erfolgskriterium prüfen | Ziel erreicht? Laufzeit + Budget eingehalten? | Regeln im Orchestrator |
| 7 | Prozess-Review + Entscheidung | Lessons Learned, Kosten; Go → Phase 6 oder zurück zu Phase X | LLM · `run_state.json` |

**Output:** `evaluation_report.md` · `leakage_audit.json` · `decision.json` (Go / No-Go + Rücksprung-Phase) · `lessons_learned.md` (optional). ✅ **G5**

## Phase 6 · Deployment — Packager-Agent *(noch offen, Entwurf)*

- [ ] Im Excalidraw noch leer. Vorschlag zum Diskutieren:

| # | Schritt | Was | Werkzeug |
| --- | --- | --- | --- |
| 1 | Finales Training | beste Pipeline + Modell auf allen Trainingsdaten fitten | sklearn · lightgbm/catboost · `joblib` |
| 2 | Projekt generieren | sauberes Python-Projekt: `src/`, `predict`-CLI, `requirements.txt` (gepinnt) | Template · `typer`/`argparse` |
| 3 | Input-Check | neue Daten gegen `schema.py` prüfen | pandera |
| 4 | Vorhersagen | `submission.csv` im geforderten Format + Format-Check (Zeilen, IDs) | pandas · `baseline/evaluate.py` |
| 5 | Tests | Smoke-Test, Schema-Test, Reproduzierbarkeit in frischer venv | pytest |
| 6 | Doku | `model_card.md`: Score, Laufzeit, Tokens, Grenzen | LLM + Template |

---

## Potenziale für Case 3 (zum gemeinsamen Verbessern)

Sortiert nach erwartetem Hebel auf die Jury-Kriterien.

### Modellqualität (30 %)

- [ ] **CV-Strategie entscheiden.** `AGENTS.md` sagt `StratifiedGroupKFold` nach `assortment_wave_id`. Aber: alle Test-Waves kommen im Train vor, und `CONTACT_01`/`CONTACT_04` liegen komplett in je einer Wave → gruppiert würden sie in ihrem Fold nie gelernt. Vorschlag: `StratifiedKFold` als Haupt-CV, gruppiert nur als Robustheits-Check. (Details: [data_overview.md](../reports/data/data_overview.md))
- [ ] **Optimierung auf Macro-F1 (Phase 4, Schritt 6)** ist vermutlich der größte Einzelhebel: 11 von 16 Klassen haben < 1 %. Klassengewichte + Schwellen pro Klasse auf OOF.
- [ ] **Stärkste Signale gezielt nutzen:** `assortment_wave_id` (Mehrheitsklasse je Wave = 92 % Accuracy) und `distributor_id` → CatBoost nativ oder OOF-Target-Encoding.
- [ ] **Domänen-Features (Phase 3):** Vorlauf Compliance → Lieferung, Lieferung innerhalb der Vertragslaufzeit, unbefristet (`2099-12-31`), Fehlt-Flags (`compliance_*`, `wave_lock_date`, `distributor_hub_code`, `is_cross_border_tariff`), Flag Mengen ≠ gleich, Flag Buying Office ≠ DC.
- [ ] **Feature Selection vorsichtig:** kann seltene Klassen verschlechtern → nur als Experiment mit/ohne.
- [ ] **False-Positive-Rate** wird in `case.md` als Metrik genannt → im Validator mit ausweisen (je Klasse).
- [ ] Synthetische Daten folgen wahrscheinlich Regeln → Kombinationen (z. B. Wave × Kategorie × Vertragsart) auf Reinheit prüfen; ein flacher Baum kann diese Regeln als Features liefern.

### Autonomie & Wiederverwendbarkeit (25 %)

- [ ] **Auto-Modus für G1/G2:** User-Bestätigungen kosten Autonomie-Punkte. Vorschlag: Agent entscheidet selbst, wenn er sich sicher ist, und fragt nur bei echter Unsicherheit (Konfidenz-Schwelle); im Wettbewerbs-Lauf vollautomatisch.
- [ ] **Keine Spaltennamen im Code** – alles aus `task_spec` / `profile`. Test: Pipeline auf einem zweiten öffentlichen Datensatz laufen lassen (z. B. ein sklearn-Datensatz) als Beleg für die Jury.
- [ ] Router + Model Registry (Inference) nur minimal umsetzen – zeigt Wiederverwendbarkeit, ist aber nicht bewertungsentscheidend.

### Zuverlässigkeit & Laufzeit (20 %)

- [ ] **Datenmenge scopen (schlank, niedrige Priorität):** Phase 2 Schritt 0 (Stichprobe nur bei großen Daten, stratifiziert, seltene Klassen komplett), Phase 3 Typen verkleinern, Phase 4 Optuna-Pruning / Successive Halving. Für Case 3 (64k × 37, 16 MB) kein Engpass – lohnt sich v. a. für Wiederverwendbarkeit mit großen Daten. Zeilen **nie** nach „Relevanz“ filtern (Verzerrung), nur exakte Duplikate entfernen.

- [ ] Jeder Agent ruft nur getestete Werkzeuge auf (kein frei generierter Analyse-Code) → reproduzierbar.
- [ ] Zeitbudget pro Phase im Orchestrator; Optuna mit `timeout`. Ziel: Gesamtlauf < 5 min auf CPU.
- [ ] Ein Befehl für alles (`run_pipeline.py`) + Lauf ohne LLM als Fallback.

### Kosteneffizienz (15 %)

- [ ] LLM sieht nur JSON-Zusammenfassungen (schon so geplant) – Größe von `profile.json` begrenzen (Top-N statt alle Spalten-Details).
- [ ] Kleineres / günstigeres Modell für Routine-Agenten (z. B. Profiler-Interpretation), großes Modell nur für Entscheidungen (Experimenter, Validator).
- [ ] Tokens + Laufzeit pro Phase messen und im Bericht ausweisen.

### Pitch (10 %)

- [ ] `experiments.jsonl` + `agent_decisions` + `decision.json` als Story: „Was hat der Agent entschieden und warum?“
- [ ] Vorher/Nachher: Baseline 0,95 → unser Score, Laufzeit, Tokens.

## Priorität der Potenziale (Empfehlung)

1. CV-Strategie entscheiden (blockiert alles Weitere)
2. Macro-F1-Optimierung: Klassengewichte + Schwellen pro Klasse
3. Auto-Modus statt User-Bestätigung bei G1/G2
4. Domänen-Features (Datumsabstände, Fehlt-Flags)
5. Datenmenge scopen (schlank)

## Offene Entscheidungen

- [ ] Orchestrierung: Claude Code (Skills + Subagenten), Claude Agent SDK oder OpenCode (laut `case.md` bereitgestellt)?
- [ ] CV-Strategie (s. o.)
- [ ] Aufgabenverteilung im Team: Skripte · Agenten/Prompts · Orchestrator · Pitch
