"""Generate predictions locally from a trusted model produced by this project."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

FORMAT_VERSION = 1


def predict_file(model_file: Path, input_file: Path, output_file: Path) -> int:
    import joblib
    import pandas as pd

    from src.data import read_csv, validate_id

    if output_file.resolve() in (input_file.resolve(), model_file.resolve()):
        raise ValueError("Choose a prediction output path separate from the input and model.")
    bundle = joblib.load(model_file)
    if not isinstance(bundle, dict) or bundle.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unrecognized model format. Use a model exported by this workflow.")
    target, id_column = bundle["target"], bundle["id_column"]
    frame = read_csv(input_file, (id_column,) if id_column else ())
    ids = validate_id(frame, id_column) if id_column else None
    required = bundle["feature_columns"]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(missing)}.")
    predictions = bundle["classifier"].predict(frame.loc[:, required])
    if len(predictions) != len(frame) or not set(predictions).issubset(bundle["classes"]):
        raise ValueError("The classifier returned an invalid prediction count or class.")

    result = pd.DataFrame({target: predictions})
    if ids is not None:
        result.insert(0, id_column, ids)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_file.parent, prefix=".predictions-") as directory:
        staged = Path(directory) / "predictions.csv"
        result.to_csv(staged, index=False, encoding="utf-8")
        os.link(staged, output_file)
    return len(result)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=Path, required=True, help="Trusted local model.joblib.")
    parser.add_argument("--input", type=Path, required=True, help="CSV to classify.")
    parser.add_argument("--out", type=Path, required=True, help="Destination prediction CSV.")


def run_command(args: argparse.Namespace) -> None:
    count = predict_file(args.model, args.input, args.out)
    print(f"Wrote {count:,} predictions to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        run_command(parser.parse_args())
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
