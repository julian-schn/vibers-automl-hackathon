# Agentic AutoML starten

## Einrichtung

Aus dem Repo-Ordner mit Python 3.11 starten. Die Demo-Abhängigkeiten enthalten Streamlit und den optionalen CatBoost-Kandidaten.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
```

## In der App

```bash
python -m streamlit run src/app.py --server.address 127.0.0.1
```

1. Trainings-CSV hochladen, Zielspalte wählen und **Training starten**. Unter **Trainingsoptionen** kannst du die Aufgabe beschreiben und Einstellungen ändern. Eine vorhandene Spalte `row_id` wird als Export-ID vorgeschlagen.
2. Nach dem Training erscheint **Ergebnis** mit Macro-F1 und bester Referenz. Unter **Auswertung und Downloads** findest du die Modellversuche, Klassenwerte, das Datenprofil und das Fragefeld.
3. Unter **Neue Zeilen vorhersagen** eine weitere CSV hochladen und die Vorhersagen herunterladen. Das gespeicherte Modell lässt sich später per CLI wiederverwenden.

## Retail-Demo und anderer Datensatz

Für die Retail-Demo in der App wählst du `contact`. Unter **Trainingsoptionen** stellst du die Validierung auf **Stratifiziert** und aktivierst **Retail-Datumsmerkmale ergänzen**.

Mit der CLI kannst du auf demselben Referenz-Split trainieren und direkt die Abgabe erstellen.

```bash
python -m src train --train data/train.csv --target contact --id-column row_id \
  --retail-features --split stratified --predict data/test_features.csv --out outputs/retail
```

Für eine andere überwachte Klassifikationsaufgabe genügen eine gelabelte CSV und deren Zielspalte.

```bash
python -m src train --train wine.csv --target wine_class --out outputs/wine
```

Mit `--max-train-rows 20000` lässt sich ein zweiter Retail-Lauf auf einer kleineren Fit-Stichprobe ausführen. Für einen fairen Vergleich dieselbe CSV, denselben Seed und dieselbe Split-Konfiguration verwenden. Der Hash der Holdout-Indizes in `report.json` hilft, identische Bewertungszeilen zu prüfen.

`--split identical` ist der Standard und gruppiert identische Feature-Zeilen. `--group-column COLUMN` verwendet eine fachliche Gruppenspalte. `--split temporal --time-column COLUMN` prüft auf späteren Zeitpunkten. Wenn die gewählte Aufteilung einzelne Klassen ausschließt, meldet die Software fehlende Klassenabdeckung. Bei Retail kommen einzelne Kontakte nur in einer Welle vor.

## Aufwandsgrenzen und Sprachmodelle

- `--max-trials` begrenzt die Kandidaten, `--search-seconds` begrenzt die Modellsuche. Die finale Bewertung und der Export laufen danach.
- `--target-macro-f1 0.95` beendet die Suche, sobald ein Kandidat in den Entwicklungsfolds diesen Wert erreicht. Der spätere Holdout berichtet die dort tatsächlich erzielte Qualität.
- Im Standardmodus laufen Vorschlag, Modellsuche und Ergebnisfragen lokal. Ein eindeutig genannter Spaltenname wird schon mit lokalen Regeln erkannt.

### OpenRouter mit Projektbudget

Verwendet für das gemeinsame 30-€-Budget einen normalen OpenRouter-Projektschlüssel mit eigenem **Ausgabenlimit ohne Reset**. OpenRouter führt Schlüssellimits in USD. Legt den USD-Betrag anhand des Preises inklusive Gebühren fest, damit die Ausgabe in Euro in eurem Budget bleibt. Nutzt denselben budgetierten Schlüssel für die Teamläufe. Bei eigenen Provider-Schlüsseln gelten zusätzlich die Kostenlimits des betreffenden Anbieters.

Schlüssel im Terminal eingeben. Im Beispiel wird ein zuvor geprüftes Schlüssellimit von **25 USD** verwendet. Ersetzt den Wert durch euer tatsächliches Projektlimit.

```zsh
read -rs "OPENROUTER_API_KEY?OpenRouter-Schlüssel: "
export OPENROUTER_API_KEY
export OPENROUTER_BUDGET_USD=25
```

In der App unter **Trainingsoptionen** **OpenRouter verwenden** aktivieren. Für die CLI den Trainingsbefehl um `--openrouter` ergänzen. Das Standardmodell ist `google/gemini-2.5-flash-lite`. Mit `OPENROUTER_MODEL` könnt ihr das Modell wechseln. `OPENROUTER_REVIEW_MODEL` ist ein optionaler separater Override für den Nachversuch. Die CLI unterstützt dafür auch die bestehenden Modell-Flags.

Vor jedem Modellaufruf prüft die Software das tatsächliche Schlüssellimit. Fehlende, zu hohe, zurückgesetzte oder fast ausgeschöpfte Limits führen zu lokalen Regeln. Die Preisobergrenze je Million Tokens beträgt 0,50 USD für Eingabe und 2,00 USD für Ausgabe. Pro Anfrage sind bis zu 320 Antworttokens zugelassen. Routing und Modell dürfen nur innerhalb dieser Preisvorgaben arbeiten.

Pro Training sind höchstens zwei Modellanfragen für Planung und Review vorgesehen. Die optional angeklickte Aufgabenbeschreibung kann eine zusätzliche Anfrage auslösen, wenn die Zielspalte unklar ist. Bericht und Ergebnisansicht zeigen die von OpenRouter gemeldeten USD-Kosten der Modellsuche. Vorhersagen und Fragen zum fertigen Bericht laufen lokal.

[OpenRouter-Schlüssellimit](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key) · [Routing und Preisgrenzen](https://openrouter.ai/docs/guides/routing/provider-selection)

## Ergebnisse und Wiederverwendung

| Datei | Inhalt |
| --- | --- |
| `task_spec.json`, `profile.json` | Eingaben, Budget und Profil der Entwicklungsdaten |
| `experiments.jsonl` | Konfiguration, Status, Folds, Ergebnisse je Klasse und Laufzeit je Versuch |
| `report.json`, `model_report.md` | Holdout-Vergleich, Stoppgrund, Suchverlauf, Sprachmodell-Nutzung und Erklärung |
| `decision.json`, `leakage_audit.json` | Qualitätsentscheidung und Ergebnis der Split-Prüfung |
| `model.joblib` | Trainiertes Modell mit Vorverarbeitung |
| `submission.csv` | Vorhersagen für die optionale Eingabedatei |

Ausgabepfade sind pro Lauf neu. Der gespeicherte Klassifikator kann lokal auf kompatible CSVs angewendet werden.

```bash
python -m src predict --model outputs/retail/model.joblib \
  --input data/test_features.csv --out outputs/replay/submission.csv
python -m unittest discover -s tests -v
```

[Architektur und Praxiseinsatz](./architecture.md)
