"""Plain-language explanations grounded in the saved run report."""

from __future__ import annotations

from unicodedata import normalize

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "random_forest_weighted": "Random Forest mit Klassengewichten",
    "extra_trees": "Extra Trees",
    "extra_trees_weighted": "Extra Trees mit Klassengewichten",
    "logistic_regression": "Logistische Regression",
    "catboost_shallow": "CatBoost mit kleinen Bäumen",
    "catboost_weighted": "CatBoost mit Klassengewichten",
    "dummy": "Häufigste Klasse",
    "decision_tree": "Referenzbaum",
}

STOP_REASONS = {
    "development_target_reached": "Die Zielqualität wurde in der Entwicklungsvalidierung erreicht.",
    "search_time_limit": "Das Zeitbudget für die Modellsuche wurde erreicht.",
    "trial_limit": "Die Anzahl erlaubter Modellversuche wurde erreicht.",
    "review_completed": "Die verfügbaren Ergebnisse rechtfertigten keinen weiteren Versuch.",
}


def model_name(model: str) -> str:
    return MODEL_NAMES.get(model, model)


def quality_summary(report: dict) -> str:
    selected = report["selected_model"]
    results = report["holdout"]
    macro = results[selected]["metrics"]["macro_f1"]
    reference = max(results[name]["metrics"]["macro_f1"] for name in ("dummy", "decision_tree"))
    return (
        f"{model_name(selected)} erreicht auf den reservierten Daten einen Macro-F1 von {macro:.2%}. "
        f"Die stärkere Referenz erreicht {reference:.2%}. "
        f"Die Differenz beträgt {(macro - reference) * 100:+.2f} Prozentpunkte."
    )


def openrouter_cost_summary(report: dict) -> str:
    usage = report["agents"]["usage"]
    requests = usage.get("openrouter_requests", 0)
    if not requests:
        issue = next((
            event.get("reason") for event in report["agents"]["events"]
            if event.get("provider") == "openrouter" and event.get("reason")
        ), None)
        messages = {
            "openrouter_project_key_limit_required": "Schlüssellimit ohne Reset und USD-Budget prüfen.",
            "openrouter_budget_exhausted": "Das verbleibende Schlüssellimit ist zu niedrig.",
            "openrouter_missing_api_key": "OPENROUTER_API_KEY fehlt.",
            "openrouter_missing_usd_budget": "OPENROUTER_BUDGET_USD fehlt.",
        }
        if issue:
            return f"Die Modellauswahl lief lokal. {messages.get(issue, 'Die OpenRouter-Prüfung wurde nicht abgeschlossen.')}"
        return ""
    accounted = usage.get("requests_with_cost", 0)
    if not accounted:
        return f"OpenRouter hat für die {requests} Modellanfragen keine Kosten gemeldet."
    return f"OpenRouter meldet {usage['cost_usd']:.6f} USD für {accounted} von {requests} Modellanfragen."


def model_report(report: dict) -> str:
    validation = report["validation"]
    selected = report["selected_model"]
    lines = [
        "# Ergebnis des Trainings", "", quality_summary(report), "",
        "Macro-F1 gibt jeder Klasse dasselbe Gewicht. Balanced Accuracy misst den durchschnittlichen "
        "Anteil erkannter Fälle pro Klasse.", "",
        STOP_REASONS[report["stop_reason"]], "",
        f"Der gemeinsame Holdout umfasst {validation['holdout_rows']:,} Zeilen. "
        f"Das exportierte Modell wurde auf {validation['deployment_fit_rows']:,} gelabelten Zeilen trainiert.", "",
        "| Modell | Macro-F1 | Balanced Accuracy | Weighted-F1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, result in report["holdout"].items():
        metric = result["metrics"]
        lines.append(
            f"| {model_name(name)} | {metric['macro_f1']:.4f} | {metric['balanced_accuracy']:.4f} "
            f"| {metric['weighted_f1']:.4f} |"
        )
    if report["decision"]["status"] == "review":
        lines.extend(["", "Die Holdout-Ergebnisse sollten vor dem Praxiseinsatz geprüft werden."])
    else:
        lines.extend(["", "Die konfigurierten Kriterien für den Holdout-Vergleich sind erfüllt."])
    if cost := openrouter_cost_summary(report):
        lines.extend(["", cost])
    target = report["target_macro_f1"]
    if target is not None:
        real = report["holdout"][selected]["metrics"]["macro_f1"]
        relation = "erreicht" if real >= target else "unterschritten"
        lines.extend(["", f"Das konfigurierte Qualitätsziel von {target:.2%} wurde im Holdout {relation}."])
    return "\n".join(lines) + "\n"


def answer_question(question: str, report: dict) -> str:
    """Answer common questions using only measured results from the selected run."""
    text = normalize("NFKC", question).casefold()
    if any(word in text for word in ("fehlalarm", "false positive", "fpr")):
        rates = report["error_analysis"]["false_positive_rate"]
        highest = sorted(
            ((name, value) for name, value in rates.items() if value is not None),
            key=lambda item: item[1], reverse=True,
        )[:3]
        rows = [f"{name} · {value:.2%}" for name, value in highest]
        return "Fehlalarmrate je Klasse unter Zeilen mit einem anderen Label.\n" + "\n".join(rows)
    if any(word in text for word in ("selten", "kontakt", "klasse", "fehler", "recall")):
        per_class = report["holdout"][report["selected_model"]]["per_class"]
        weakest = sorted(per_class.items(), key=lambda item: (item[1]["f1"], item[1]["support"]))[:3]
        rows = [f"{label}: F1 {metric['f1']:.2%}, Recall {metric['recall']:.2%}, {metric['support']} Beispiele"
                for label, metric in weakest]
        return "Die drei niedrigsten F1-Werte im Holdout:\n" + "\n".join(rows)
    if any(word in text for word in ("zeit", "lang", "kosten", "token", "stopp", "dauer")):
        usage = report["agents"]["usage"]
        tokens = usage["input_tokens"] + usage["output_tokens"]
        accounting = "gemeldete Tokens" if usage["requests_with_usage"] == usage["requests"] else "gemeldete Tokens (Teilmenge)"
        return (
            f"Der Lauf dauerte {report['elapsed_seconds']:.1f} Sekunden. "
            f"Er umfasste {len(report['trials'])} Modellversuche und {usage['requests']} LLM-Anfragen "
            f"mit {tokens} {accounting}. {STOP_REASONS[report['stop_reason']]} "
            f"{openrouter_cost_summary(report)}"
        )
    if any(word in text for word in ("zeilen", "stichprobe", "daten", "weniger", "split")):
        validation = report["validation"]
        return (
            f"Der Holdout hatte {validation['holdout_rows']:,} Zeilen. "
            f"Für dessen Bewertung trainierten alle Modelle auf {validation['holdout_fit_rows']:,} Zeilen. "
            "Eine Trainingsobergrenze verringert nur die Fit-Daten und lässt die Bewertungszeilen unverändert."
        )
    if any(word in text for word in ("modell", "gut", "macro", "vergleich", "baseline", "referenz", "gewonnen")):
        return quality_summary(report) + " Macro-F1 gewichtet alle Klassen gleich."
    return "Frag nach Modellqualität, schwachen Klassen, Laufzeit, Tokens oder der verwendeten Stichprobe."
