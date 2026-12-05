import unittest

from src.evaluation import deployment_decision, error_analysis, score


class EvaluationTest(unittest.TestCase):
    def test_metrics_and_support_match_official_evaluator(self):
        result = score(["a", "a", "a", "b"], ["a", "a", "a", "a"])
        self.assertAlmostEqual(result["metrics"]["macro_f1"], 3 / 7, places=6)
        self.assertEqual(result["metrics"]["balanced_accuracy"], 0.5)
        self.assertEqual(result["per_class"]["b"]["support"], 1)

    def test_rejects_mismatched_prediction_counts(self):
        with self.assertRaisesRegex(ValueError, "Row count mismatch"):
            score(["a", "b"], ["a"])

    def test_confusion_matrix_and_false_positive_rate(self):
        result = error_analysis(["a", "a", "b", "b"], ["a", "b", "b", "b"])
        self.assertEqual(result["labels"], ["a", "b"])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["false_positive_rate"], {"a": 0.0, "b": 0.5})

    def test_holdout_approval_considers_baseline_and_optional_threshold(self):
        self.assertEqual(deployment_decision(.90, True, None)["status"], "go")
        review = deployment_decision(.90, False, .95)
        self.assertEqual(review["status"], "review")
        self.assertEqual(review["reasons"], ["baseline_not_beaten", "holdout_target_missed"])


if __name__ == "__main__":
    unittest.main()
