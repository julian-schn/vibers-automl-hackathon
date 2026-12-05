# Messungen des AutoML-Prototyps

Lokale CPU-Läufe auf `prototype/anas` mit Seed 42. Die Retail-Zeilen verwenden den stratifizierten 80/20-Split des Starterpakets. Beide Stichprobengrößen wurden auf **denselben 12.811 Holdout-Zeilen** geprüft. Für die verkleinerte Variante trainierten auch die Referenzen auf der kleineren Stichprobe.

| Datum | Autor | Branch | Modell und Lauf | CV Macro-F1 | CV Balanced Accuracy | Holdout Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 2026-12-05 | Codex | prototype/anas | Retail · Random Forest, generische Vorverarbeitung | 0,8902 | 0,8772 | 0,9491 |
| 2026-12-05 | Codex | prototype/anas | Retail · Random Forest, Retail-Option, 51.242 Fit-Zeilen | 0,8878 | 0,8765 | **0,9570** |
| 2026-12-05 | Codex | prototype/anas | Retail · Random Forest, Retail-Option, 20.000 Fit-Zeilen | 0,8915 | 0,8741 | 0,9265 |
| 2026-12-05 | Codex | prototype/anas | Retail · CatBoost-Pilot, 20.000 Fit-Zeilen | — | — | Zeitlimit erreicht |
| 2026-12-05 | Codex | prototype/anas | Wine · Random Forest | 0,9634 | 0,9662 | — |
| 2026-12-05 | Codex | prototype/anas | Wine · logistische Regression, vom Workflow ausgewählt | 0,9719 | 0,9763 | 1,0000 (36 Zeilen) |

Der Retail-Referenzbaum erreicht bei 51.242 Fit-Zeilen **0,9498 Macro-F1**. Die Retail-Option reproduziert den bekannten Random-Forest-Wert aus dem Notebook und erzeugt eine Abgabe mit den 15.944 ursprünglichen Test-IDs. Die Stichprobe spart Fit-Zeilen und liegt in diesem Lauf rund **3,05 Prozentpunkte** unter der Vollvariante. Für Wine blieb dieselbe Anwendung aktiv. Die Zielspalte war `wine_class`, die Retail-Option war deaktiviert.
