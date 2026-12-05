import io
import json
import unittest
from unittest.mock import patch

from src.agents import Agents


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "rows": 30, "feature_count": 1, "class_counts": {"private-label": 30},
            "features": [{"column": "private-column", "kind": "date", "missing": 2, "distinct": 7, "constant": False}],
        }

    def test_planner_sends_only_aggregates_and_records_usage(self):
        response = {
            "choices": [{"message": {"content": '{"candidates":["second"]}'}}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 6},
        }
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            with patch("src.agents.urlopen", return_value=io.StringIO(json.dumps(response))) as send:
                agents = Agents("test-model")
                self.assertEqual(agents.plan(self.profile, {"first": "One", "second": "Two"}, 1), ["second"])
        request = send.call_args.args[0]
        self.assertNotIn(b"private-label", request.data)
        self.assertNotIn(b"private-column", request.data)
        self.assertEqual(agents.usage["input_tokens"], 25)
        self.assertEqual(agents.usage["output_tokens"], 6)
        self.assertEqual(agents.usage["requests"], 1)

    def test_malformed_plan_falls_back_to_allowlist(self):
        agents = Agents()
        with patch.object(agents, "_ask", return_value={"candidates": [{"unknown": "value"}]}):
            self.assertEqual(agents.plan(self.profile, {"approved": "One"}, 1), ["approved"])
        self.assertEqual(agents.events[-1]["mode"], "rules")

    def test_reviewer_can_stop_or_choose_untried_candidate(self):
        agents = Agents()
        candidates = {"remaining": "One"}
        with patch.object(agents, "_ask", return_value={"candidate": None}):
            self.assertIsNone(agents.review([], candidates, 10.0))
        with patch.object(agents, "_ask", return_value={"candidate": "unknown"}):
            self.assertEqual(agents.review([], candidates, 10.0), "remaining")

    def test_requirements_falls_back_to_one_exact_column(self):
        agents = Agents()
        self.assertEqual(agents.requirements("Bitte target vorhersagen", ["target", "feature"]), {"target": "target"})
        self.assertEqual(agents.requirements("target aus feature", ["target", "feature"]), {"target": None})

    def test_reviewer_can_use_a_separately_configured_model(self):
        response = {
            "choices": [{"message": {"content": '{"candidate":null}'}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 3},
        }
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            with patch("src.agents.urlopen", return_value=io.StringIO(json.dumps(response))) as send:
                agents = Agents("planner-model", "review-model")
                self.assertIsNone(agents.review([], {"approved": "Example"}, 5))
        self.assertEqual(json.loads(send.call_args.args[0].data)["model"], "review-model")
        self.assertEqual(agents.events[0]["output_tokens"], 3)


if __name__ == "__main__":
    unittest.main()
