"""Train, validate, and run tabular classifiers from a local terminal."""

from __future__ import annotations

import argparse
from pathlib import Path

from src import predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Run the AutoML workflow and export a classifier.")
    train.add_argument("--train", type=Path, required=True, help="Labeled training CSV.")
    train.add_argument("--target", required=True, help="Name of the target column.")
    train.add_argument("--id-column", help="Unique ID to preserve in predictions.")
    train.add_argument("--predict", type=Path, help="Optionally classify this CSV in the same run.")
    train.add_argument("--out", type=Path, required=True, help="New directory for all run artifacts.")
    train.add_argument("--split", choices=("identical", "stratified", "temporal"), default="identical")
    train.add_argument("--group-column", help="Use this column in place of exact feature groups.")
    train.add_argument("--time-column", help="Timestamp column for --split temporal.")
    train.add_argument("--holdout-size", type=float, default=0.20)
    train.add_argument("--cv-folds", type=int, default=3)
    train.add_argument("--max-trials", type=int, default=3)
    train.add_argument("--max-train-rows", type=int, help="Stratified cap on each fit, keeping evaluation fixed.")
    train.add_argument("--target-macro-f1", type=float, help="Stop searching once development CV reaches this score.")
    train.add_argument("--search-seconds", type=float, default=180.0)
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--retail-features", action="store_true", help="Use Retail date relations and the original tree baseline.")
    train.add_argument("--exclude-column", dest="exclude_columns", action="append", default=[])
    train.add_argument("--openrouter", action="store_true", help="Use OpenRouter with a checked project credit limit.")
    train.add_argument("--agent-model", help="Opt in to the named OpenAI-compatible chat model for planning and review.")
    train.add_argument("--agent-review-model", help="Override the model used for the optional review call.")
    predict.add_arguments(commands.add_parser("predict", help="Classify a CSV with a trusted saved model."))
    args = parser.parse_args()

    try:
        if args.command == "predict":
            predict.run_command(args)
            return

        from src.workflow import TaskSpec, run

        values = vars(args)
        del values["command"]
        values["exclude_columns"] = tuple(values["exclude_columns"])
        report = run(TaskSpec(**values))
        for name, result in report["holdout"].items():
            metrics = result["metrics"]
            print(f"{name:24s} Macro-F1 {metrics['macro_f1']:.4f} | Balanced Acc {metrics['balanced_accuracy']:.4f}")
        print(f"Beats both baselines: {'yes' if report['beats_both_baselines'] else 'no'}")
        print(f"Artifacts: {args.out}")
    except ImportError as error:
        parser.exit(1, f"Could not load a dependency: {error}. Install requirements.txt.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
