"""Small local UI for training and applying a CSV classifier."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agents import Agents
from src.openrouter import configured_budget
from src.predict import predict_file
from src.reporting import STOP_REASONS, answer_question, model_name, openrouter_cost_summary
from src.workflow import TaskSpec, run


SPLIT_NAMES = {
    "identical": "Gruppiert · identische Zeilen oder Gruppenspalte",
    "stratified": "Stratifiziert · ähnliche Klassenanteile",
    "temporal": "Zeitlich · aus früheren Daten lernen",
}


def get_columns(contents: bytes) -> list[str]:
    with io.TextIOWrapper(io.BytesIO(contents), encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream), [])


def suggest_task(
    prompt: str, columns: list[str], key: str, agent_model: str | None, openrouter: bool,
) -> None:
    suggestion = Agents(agent_model, openrouter=openrouter).requirements(prompt, columns)
    if not suggestion.get("target"):
        st.session_state[f"{key}_hint"] = "Nenne den genauen Spaltennamen oder wähle die Zielspalte direkt."
        return
    for role, name in suggestion.items():
        if role in {"target", "id_column", "group_column", "time_column"} and name:
            st.session_state[f"{key}_{role}"] = name
    if suggestion.get("time_column"):
        st.session_state[f"{key}_split"] = "temporal"
    elif suggestion.get("group_column"):
        st.session_state[f"{key}_split"] = "identical"
    st.session_state[f"{key}_hint"] = "Prüfe die vorgeschlagenen Spalten vor dem Training."


def settings(contents: bytes, columns: list[str]) -> dict:
    key = hashlib.sha256(contents).hexdigest()[:16]
    target = st.selectbox("Zielspalte", [None, *columns], key=f"{key}_target",
                          format_func=lambda value: value or "Bitte wählen")
    options = [None, *[name for name in columns if name != target]]
    openrouter_available = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    agent_model = os.getenv("AUTOML_AGENT_MODEL") if not openrouter_available else None
    review_model = os.getenv("AUTOML_REVIEW_MODEL") if not openrouter_available else None

    with st.expander("Trainingsoptionen"):
        id_column = st.selectbox(
            "ID-Spalte für die Ausgabe", options, key=f"{key}_id_column",
            index=options.index("row_id") if "row_id" in options else 0,
            format_func=lambda value: value or "Keine",
        )
        available = [name for name in options if name not in (None, id_column)]
        if openrouter_available:
            llm = st.checkbox("OpenRouter verwenden", disabled=not configured_budget())
            if not configured_budget():
                st.caption("Lege OPENROUTER_BUDGET_USD und das passende Schlüssellimit fest.")
        else:
            llm = st.checkbox("LLM-Unterstützung", disabled=not agent_model)
        if llm:
            st.caption("Die Aufgabenauswahl nutzt Beschreibung und Spaltennamen. CSV-Werte bleiben lokal.")
        prompt = st.text_input("Aufgabe beschreiben", placeholder="Beispiel · Sage contact voraus")
        st.button("Ziel vorschlagen", disabled=not prompt.strip(), on_click=suggest_task,
                  args=(prompt, columns, key, agent_model if llm else None, llm and openrouter_available))
        if hint := st.session_state.get(f"{key}_hint"):
            st.info(hint)
        split = st.selectbox("Validierungsart", list(SPLIT_NAMES), key=f"{key}_split", format_func=SPLIT_NAMES.get)
        group = st.selectbox("Gruppenspalte", [None, *available], key=f"{key}_group_column",
                             format_func=lambda value: value or "Identische Merkmale") if split == "identical" else None
        timestamp = st.selectbox("Zeitspalte", [None, *available], key=f"{key}_time_column",
                                 format_func=lambda value: value or "Bitte wählen") if split == "temporal" else None
        excluded = st.multiselect("Merkmale ausschließen", available)
        retail = st.checkbox("Retail-Datumsmerkmale ergänzen")
        budget, limit = st.columns(2)
        max_trials = budget.number_input("Maximale Versuche", 1, 10, value=3)
        seconds = limit.number_input("Suchzeit in Sekunden", 5, 7200, value=180)
        size, quality = st.columns(2)
        max_rows = size.number_input("Fit-Zeilen · 0 = alle", min_value=0, step=100, value=0)
        goal = quality.number_input("Macro-F1-Ziel · 0 = offen", min_value=0.0, max_value=1.0, step=.01)
    return {
        "target": target, "id_column": id_column, "group_column": group, "time_column": timestamp,
        "exclude_columns": tuple(excluded), "retail_features": retail, "split": split,
        "max_trials": max_trials, "search_seconds": seconds, "max_train_rows": max_rows or None,
        "target_macro_f1": goal or None, "agent_model": agent_model if llm else None,
        "agent_review_model": review_model if llm else None,
        "openrouter": llm and openrouter_available,
    }


def train_panel() -> None:
    with st.container(border=True):
        st.subheader("Modell trainieren")
        uploaded = st.file_uploader("Trainings-CSV", type="csv", key="train")
        if uploaded is None:
            return

        contents = uploaded.getvalue()
        try:
            columns = get_columns(contents)
        except (UnicodeError, csv.Error):
            columns = []
        if not columns or any(not name.strip() for name in columns) or len(set(columns)) != len(columns):
            st.error("Die CSV braucht eindeutige Spaltennamen und UTF-8-Kodierung.")
            return

        config = settings(contents, columns)
        st.button(
            "Training starten", type="primary", disabled=config["target"] is None,
            on_click=queue_training, args=(contents, config),
        )


def queue_training(contents: bytes, config: dict) -> None:
    st.session_state["queued_training"] = (contents, config)


def train(contents: bytes, config: dict) -> None:
    workspace = tempfile.TemporaryDirectory(prefix="automl-demo-")
    folder = Path(workspace.name)
    progress = st.empty()
    with progress.status("Modell wird trainiert") as status:
        try:
            source = folder / "train.csv"
            source.write_bytes(contents)
            report = run(TaskSpec(train=source, out=folder / "model", **config), progress=status.write)
        except (OSError, ValueError, RuntimeError) as error:
            workspace.cleanup()
            status.update(label="Training fehlgeschlagen", state="error")
            st.error(str(error))
            return

    progress.empty()
    previous = st.session_state.get("workspace")
    if previous is not None:
        previous.cleanup()
    st.session_state.update(workspace=workspace, report=report, show_training=False)
    st.session_state.pop("submission", None)
    st.session_state.pop("explain_result", None)

def report_details(report: dict, folder: Path) -> None:
    chosen = report["selected_model"]
    results = report["holdout"]
    with st.expander("Auswertung und Downloads"):
        view = st.radio("Details", ["Modelle", "Klassen", "Datenprofil"], horizontal=True)
        if view == "Modelle":
            scores = {model_name(name): result["metrics"] for name, result in results.items()}
            table = pd.DataFrame.from_dict(scores, orient="index")
            st.dataframe(table[["macro_f1", "balanced_accuracy", "weighted_f1", "accuracy"]], use_container_width=True)
            st.dataframe(pd.DataFrame([
                {"Modell": model_name(trial["model"]), "Status": trial["status"],
                 "Macro-F1 (CV)": trial.get("mean_cv", {}).get("macro_f1"), "Sekunden": trial["seconds"]}
                for trial in report["trials"]
            ]), hide_index=True, use_container_width=True)
        elif view == "Klassen":
            details = report["error_analysis"]
            class_table = pd.DataFrame(results[chosen]["per_class"]).T
            class_table["false_positive_rate"] = pd.Series(details["false_positive_rate"])
            st.dataframe(class_table, use_container_width=True)
            labels = details["labels"]
            st.caption("Konfusionsmatrix · Zeilen sind tatsächliche, Spalten vorhergesagte Klassen.")
            matrix = pd.DataFrame(details["confusion_matrix"], index=labels, columns=labels)
            st.dataframe(matrix, use_container_width=True)
        else:
            profile = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
            st.dataframe(pd.DataFrame(profile["features"]), hide_index=True, use_container_width=True)
            st.json(report["validation_audit"])

        with st.form("report_question"):
            question = st.text_input("Frage zum Ergebnis", placeholder="Welche Klassen sind schwierig?")
            ask = st.form_submit_button("Antwort anzeigen")
        if ask and question.strip():
            st.session_state["explain_result"] = answer_question(question, report)
        if answer := st.session_state.get("explain_result"):
            st.text(answer)
        downloads = st.columns(3)
        for column, label, name in zip(
            downloads, ("Modell", "Bericht", "JSON"),
            ("model.joblib", "model_report.md", "report.json"),
        ):
            column.download_button(label, (folder / name).read_bytes(), name)


def result_panel(report: dict, folder: Path) -> None:
    selected = report["selected_model"]
    results = report["holdout"]
    macro_f1 = results[selected]["metrics"]["macro_f1"]
    reference = max(results[name]["metrics"]["macro_f1"] for name in ("dummy", "decision_tree"))
    with st.container(border=True):
        st.subheader("Ergebnis")
        st.write(f"{model_name(selected)} · {report['validation']['holdout_rows']:,} Prüfzeilen")
        left, right = st.columns(2)
        left.metric("Macro-F1", f"{macro_f1:.4f}")
        right.metric("Beste Referenz", f"{reference:.4f}")
        st.caption("Macro-F1 gibt jeder Klasse dasselbe Gewicht.")
        if report["decision"]["status"] == "review":
            st.warning("Die Holdout-Ergebnisse sollten vor dem Praxiseinsatz geprüft werden.")
        st.caption(STOP_REASONS[report["stop_reason"]])
        if cost := openrouter_cost_summary(report):
            st.caption(cost)
        report_details(report, folder)


def prediction_panel(folder: Path) -> None:
    with st.container(border=True):
        st.subheader("Neue Zeilen vorhersagen")
        uploaded = st.file_uploader(
            "CSV für die Vorhersage", type="csv", key="predict",
            on_change=lambda: st.session_state.pop("submission", None),
        )
        if uploaded is not None and st.button("Vorhersagen erstellen", type="primary"):
            st.session_state.pop("submission", None)
            with tempfile.TemporaryDirectory(prefix="automl-prediction-") as directory:
                source = Path(directory) / "predict.csv"
                submission = Path(directory) / "submission.csv"
                try:
                    source.write_bytes(uploaded.getvalue())
                    count = predict_file(folder / "model.joblib", source, submission)
                except (OSError, ValueError) as error:
                    st.error(str(error))
                else:
                    st.session_state["submission"] = (count, submission.read_bytes())
        if saved := st.session_state.get("submission"):
            count, data = saved
            st.success(f"{count:,} Vorhersagen erstellt.")
            st.download_button("CSV herunterladen", data, "submission.csv", "text/csv")


def show_training(value: bool) -> None:
    st.session_state["show_training"] = value


st.set_page_config(page_title="Tabellen klassifizieren", layout="centered")
st.markdown(
    """<style>
    [data-testid="stMainBlockContainer"] { max-width: 46rem; padding-top: 2.5rem; }
    [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
    </style>""",
    unsafe_allow_html=True,
)
st.title("Tabellen klassifizieren")
if pending := st.session_state.pop("queued_training", None):
    train(*pending)
report = st.session_state.get("report")
if report is None or st.session_state.get("show_training"):
    if report is not None:
        st.button("Zurück zum Ergebnis", on_click=show_training, args=(False,))
    train_panel()
else:
    folder = Path(st.session_state["workspace"].name) / "model"
    result_panel(report, folder)
    prediction_panel(folder)
    st.button("Neues Modell trainieren", on_click=show_training, args=(True,))
