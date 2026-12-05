import csv
import importlib.util
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

if not all(importlib.util.find_spec(name) for name in ("joblib", "numpy", "pandas", "sklearn")):
    raise unittest.SkipTest("Install requirements.txt for workflow integration tests.")

import pandas as pd

from src.data import build_validation, sample_positions
from src.predict import predict_file
from src.trials import run_trial
from src.workflow import TaskSpec, run, search


class WorkflowTest(unittest.TestCase):
    def test_grouped_cv_and_holdout_keep_groups_disjoint(self):
        groups = pd.Series([str(i) for i in range(24) for _ in range(2)])
        labels = pd.Series(["a" if i % 2 else "b" for i in range(24) for _ in range(2)])
        validation = build_validation(labels, groups, 0.2, 3, 42)
        dev, holdout = validation.development, validation.holdout
        self.assertFalse(set(groups.iloc[dev]).intersection(groups.iloc[holdout]))
        for train_positions, val_positions in validation.folds:
            self.assertFalse(set(groups.iloc[dev[train_positions]]).intersection(groups.iloc[dev[val_positions]]))
            self.assertEqual(set(labels.iloc[dev[val_positions]]), {"a", "b"})

    def test_train_and_predict_preserve_id_strings_and_handle_unseen_values(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            train, test = folder / "train.csv", folder / "test.csv"
            with train.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["id", "status", "amount", "segment"])
                for i in range(72):
                    writer.writerow([f"{i:04d}", "open" if i < 36 else "closed", i, ["", "AA", "BB"][i % 3]])
            test.write_text("id,amount,segment\n0002,38,NEW\n0001,12,\n", encoding="utf-8")
            output = folder / "run"
            result = run(
                TaskSpec(train, "status", output, id_column="id", predict=test, max_trials=1, max_train_rows=24),
                progress=lambda message: None,
            )
            self.assertEqual(result["submission_rows"], 2)
            self.assertEqual(result["stop_reason"], "trial_limit")
            self.assertEqual(result["trials"][0]["model"], "random_forest")
            self.assertEqual(
                result["holdout"]["random_forest"]["metrics"]["rows_evaluated"], result["validation"]["holdout_rows"],
            )
            self.assertEqual(result["validation"]["training_rows_per_fold"], [24, 24, 24])
            self.assertEqual(result["validation"]["deployment_fit_rows"], 24)
            self.assertTrue((output / "model_report.md").is_file())
            self.assertTrue((output / "decision.json").is_file())
            self.assertTrue((output / "leakage_audit.json").is_file())
            self.assertEqual(result["validation_audit"]["holdout_row_overlap"], 0)
            self.assertEqual(result["validation_audit"]["holdout_group_overlap"], 0)
            self.assertEqual(result["validation"]["holdout_rows_with_development_feature_twin"], 0)
            self.assertIn("dummy", result["holdout"])
            self.assertIn("decision_tree", result["holdout"])
            with (output / "submission.csv").open(newline="", encoding="utf-8") as file:
                predictions = csv.DictReader(file)
                self.assertEqual(predictions.fieldnames, ["id", "status"])
                self.assertEqual([row["id"] for row in predictions], ["0002", "0001"])
            self.assertTrue((output / "profile.json").is_file())
            duplicate_ids = folder / "duplicate.csv"
            duplicate_ids.write_text("id,amount,segment\n01,8,AA\n01,12,BB\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate values"):
                predict_file(output / "model.joblib", duplicate_ids, folder / "invalid.csv")

    def test_sampling_preserves_rare_classes_and_is_reproducible(self):
        labels = pd.Series(["rare"] * 4 + ["middle"] * 12 + ["common"] * 140)
        original = sample_positions(labels, 30, 42)
        again = sample_positions(labels, 30, 42)
        self.assertEqual(list(original), list(again))
        self.assertEqual(len(original), 30)
        counts = labels.iloc[original].value_counts()
        self.assertEqual(counts["rare"], 4)
        self.assertGreaterEqual(counts["middle"], 10)

    def test_temporal_validation_keeps_timestamp_order_and_ties(self):
        times = pd.Series([str(pd.Timestamp("2024-01-01") + pd.Timedelta(days=i // 2)) for i in range(40)])
        labels = pd.Series(["a", "b"] * 20)
        result = build_validation(labels, None, 0.2, 3, 42, times=times)
        self.assertLess(times.iloc[result.development].max(), times.iloc[result.holdout].min())
        for fit, validation in result.folds:
            self.assertLess(
                times.iloc[result.development[fit]].max(), times.iloc[result.development[validation]].min()
            )

    def test_worker_times_out_without_consuming_a_partial_result(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.trials.subprocess.run", side_effect=subprocess.TimeoutExpired("worker", timeout=1)):
                trial = run_trial(Path(directory), {"settings": {"threads": 1}}, time.perf_counter() + 1)
        self.assertEqual(trial["status"], "timeout")
        self.assertNotIn("mean_cv", trial)

    def test_search_starts_with_random_forest_and_stops_at_target(self):
        frame = pd.DataFrame({"value": range(40)})
        labels = pd.Series(["a", "b"] * 20)
        dev_profile = {"rows": 40, "features": [], "class_counts": {"a": 20, "b": 20}}
        mock_result = {"status": "complete", "seconds": .01,
                       "mean_cv": {"macro_f1": .94, "balanced_accuracy": .94},
                       "macro_f1_std": .01, "class_cv": {}}
        spec = TaskSpec(Path("unused.csv"), "label", Path("unused"), target_macro_f1=.90)
        with patch("src.workflow.run_trial", return_value=mock_result) as trial:
            trials, agents, reason, _ = search(spec, frame, labels, [], dev_profile, lambda message: None)
        self.assertEqual(reason, "development_target_reached")
        self.assertEqual(trial.call_count, 1)
        self.assertEqual(trials[0]["model"], "random_forest")
        self.assertEqual(agents.events, [])


if __name__ == "__main__":
    unittest.main()
