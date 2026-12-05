# Architektur für tabellarische Klassifikation

Die Anwendung lernt aus einer gelabelten CSV. Im ersten Schritt wählen Nutzer die Zielspalte oder beschreiben die Aufgabe in Worten. Beide Wege führen zu denselben überprüfbaren Einstellungen. Nach dem Training können Nutzer den Bericht lesen, Fragen zu den Ergebnissen stellen und mit dem gespeicherten Modell eine neue CSV klassifizieren.

## Umsetzung für den Hackathon

```mermaid
flowchart TD
    A["Gelabelte CSV und Ziel"] --> B["Datenprofil und feste Splits"]
    B --> C["Erster Versuch mit Random Forest"]
    C --> D{"Ziel oder Budget erreicht?"}
    D -->|Weiter| E["Katalog prüfen und weitere Variante testen"]
    E --> F["Optionaler Review mit einem Nachversuch"]
    D -->|Fertig| G["Holdout mit Referenzen vergleichen"]
    F --> G
    G --> H["Modellpaket und verständlicher Bericht"]
    H --> I["Neue CSV lokal vorhersagen"]
```

| Schritt | Entscheidung und Ergebnis |
| --- | --- |
| Aufgabe klären | Die Zielspalte ist Pflicht. Eine Beschreibung kann Spalten vorschlagen. Nutzer können den Vorschlag ändern. Bei fehlender eindeutiger Zielspalte reicht eine gezielte Auswahl. |
| Profil und Vorbereitung | Python beschreibt Typen, Fehlwerte, Kardinalität, Rollen, Klassen und Gruppen. Es weist auf konstante oder identische Spalten und widersprüchliche Zeilen hin. Die Daten bleiben lokal. |
| Modellieren | Random Forest startet als Referenz für die Suche. Der Katalog stellt lauffähige Varianten aus Random Forest, Extra Trees, logistischer Regression und optional CatBoost bereit. Die lineare Pipeline skaliert Werte und nutzt One-Hot-Encoding. CatBoost verarbeitet Kategorien nativ. |
| Bewerten | Die Kandidaten sehen dieselben Validierungszeilen. Python rangiert nach Macro-F1, dann Balanced Accuracy und bei Gleichstand nach Laufzeit. Den reservierten Holdout sieht nur der abschließende Vergleich mit Mehrheitsmodell und Referenzbaum. |
| Nutzen | Der einfache Bericht erklärt Qualitätswerte und Suchstopp. Die erweiterte Ansicht zeigt Versuche, Klassenmetriken und Datenprofil. Das Modellpaket enthält die gefittete Vorverarbeitung. Der Bericht lässt sich auch als Markdown exportieren. |

Die Software unterstützt binäre und mehrklassige **überwachte Klassifikation**. Typen, Häufigkeiten, Gruppen und Metriken bestimmen die Optionen für jeden Datensatz neu. Retail-spezifische Datumsabstände sind eine optionale Konfiguration. Identische Zeilen bleiben im Standard-Split zusammen. Mit einer Gruppenspalte oder Zeitspalte kann die Validierung an wiederholte Einheiten oder Vorhersagen für spätere Daten angepasst werden.

## Wie die Agenten entscheiden

| Aufruf | Wann er läuft | Eingabe und Entscheidung |
| --- | --- | --- |
| Aufgabe verstehen | Nutzer wählt „Aufgabe beschreiben“. | Aus Beschreibung und Spaltenliste nur vorhandene Ziel-, ID-, Gruppen- und Zeitspalten vorschlagen. Unklare Rollen bleiben offen. |
| Modellplan | Nach Random Forest, wenn ein weiterer Startversuch ins Budget passt. | Aggregiertes Profil, Ergebnis des ersten Versuchs und aktuelle Kandidaten-IDs. Begründet auswählen, welche Konfiguration der Katalog als Nächstes ausführt. |
| Review | Nach den Startversuchen, falls ein Nachversuch möglich ist. | Entwicklungsmetriken, F1-Streuung über die Folds, Recall seltener Klassen und Laufzeit. Eine weitere Konfiguration wählen oder die Suche beenden. |
| Fragen zum Ergebnis | Auf der Ergebnisseite. | Geschriebene Fragen zu Qualität, schwachen Klassen, Datenumfang oder Kosten werden aus den gespeicherten Messwerten beantwortet. |

Planer und Reviewer können denselben schnellen LLM-Endpunkt verwenden. Ein explizit konfiguriertes Review-Modell kann davon abweichen. Für einen fairen Vergleich der Sprachmodelle bleiben Datensatz, Split und Suchbudget gleich. Im Bericht stehen Entscheidungen, Versuche, Laufzeiten und vom Anbieter gemeldete Tokens der Modellsuche. Ohne API-Konfiguration übernimmt eine lokale Regelsteuerung. Sie kann beispielsweise Klassengewichte prüfen, wenn der aktuell beste Kandidat seltene Klassen übersieht.

## Evaluation und Freigabe

Der Validator berechnet die Metriken des Starterpakets auf denselben reservierten Zeilen für Gewinner und Referenzen. Der Bericht enthält eine Konfusionsmatrix, Recall und Fehlalarmrate je Klasse. Die Fehlalarmrate misst, wie oft eine Klasse für Zeilen mit einem anderen tatsächlichen Label vorhergesagt wird.

`leakage_audit.json` dokumentiert, ob Ziel oder ID in den Merkmalen liegen und ob Zeilen, Gruppen oder identische Featurewerte über die Split-Grenze vorkommen. `decision.json` gibt `go` aus, wenn beide Referenzen und ein gegebenenfalls konfiguriertes Qualitätsziel im Holdout geschlagen beziehungsweise erreicht sind. Andernfalls markiert `review` den Export zur Prüfung. Target-Shuffle, gepaarte Signifikanztests und SHAP sind weiterführende Prüfungen aus dem Teamkonzept.

## Budget und Datenmenge

Standard sind bis zu **drei Kandidaten**. Random Forest belegt den ersten Platz im Ablauf, ein Herausforderer den zweiten, ein begründeter Nachversuch den dritten. Eine definierte Zielqualität kann die Suche früher beenden. Die verbleibende Suchzeit wird auf offene Kandidatenplätze verteilt. Ein Zeitlimit beendet auch einen bereits laufenden Suchversuch im Worker-Prozess. Holdout-Vergleich, finaler Fit und Export brauchen zusätzlich Zeit. Nach dem Stopp bleibt der beste abgeschlossene Versuch verfügbar. Bei einem neuen Lauf können Nutzer das Budget oder die Zielqualität ändern.

Für einen Test mit weniger Daten limitiert `--max-train-rows` jeweils die Fit-Zeilen. Die Stichprobe erhält pro Klasse bis zu zehn vorhandene Fälle als Mindestmenge und zieht den Rest proportional. Die Validierungs- und Holdout-Zeilen bleiben gleich. So ist ein Voll- und Teillauf auf demselben Split vergleichbar. Die aktuelle Variante liest die CSV vor der Stichprobe in den Speicher.

## Ausblick für den Praxiseinsatz

- Jobs im Hintergrund ausführen und Modelle samt Daten- und Konfigurationsversion registrieren. Die App kann dann ein vorhandenes Modell wiederverwenden oder einen Trainingslauf starten.
- Bei Produktionstabellen in Millionenhöhe das Profil und die Stichprobe direkt aus der Datenquelle erzeugen. Danach erst die benötigten Zeilen laden.
- Bei fachlich mehrdeutigen Zielspalten, offenen Zeitbezügen oder einem ausgeschöpften Kostenbudget gezielt rückfragen. Normale Läufe kommen mit einer Zielspalte und einer automatischen Suche aus.
- Mit Fachexperten regelmäßig prüfen, ob Felder zum Vorhersagezeitpunkt verfügbar und noch sinnvoll sind. Feldhinweise im Profil unterstützen diese Entscheidung.

Die Startbefehle und die Ausgaben stehen in [Prototyp ausführen](./prototype.md).
