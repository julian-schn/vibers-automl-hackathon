import io
import json
import unittest
from unittest.mock import patch

from src.agents import Agents
from src.openrouter import API_URL, DEFAULT_MODEL, MAX_COMPLETION_TOKENS


def response(payload):
    return io.StringIO(json.dumps(payload))


class OpenRouterTest(unittest.TestCase):
    def setUp(self):
        environment = patch.dict("os.environ", {
            "OPENROUTER_API_KEY": "fake-key",
            "OPENROUTER_BUDGET_USD": "25",
        }, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.profile = {
            "rows": 40, "feature_count": 1, "class_counts": {"private-label": 40},
            "features": [{"column": "private-column", "kind": "date", "missing": 0, "distinct": 7, "constant": False}],
        }

    def test_paid_request_uses_price_caps_and_records_reported_cost(self):
        metadata = {"data": {"limit": 25, "limit_reset": None, "limit_remaining": 2}}
        completion = {
            "choices": [{"message": {"content": '{"candidates":["second"]}'}}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 6, "cost": 0.000024},
        }
        agents = Agents(openrouter=True)
        with patch("src.openrouter.urlopen", return_value=response(metadata)) as lookup:
            with patch("src.agents.urlopen", return_value=response(completion)) as send:
                result = agents.plan(self.profile, {"first": "One", "second": "Two"}, 1)
        self.assertEqual(result, ["second"])
        self.assertEqual(lookup.call_args.args[0].full_url, f"{API_URL}/key")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, f"{API_URL}/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-key")
        body = json.loads(request.data)
        self.assertEqual(body["model"], DEFAULT_MODEL)
        self.assertEqual(body["max_completion_tokens"], MAX_COMPLETION_TOKENS)
        self.assertEqual(body["provider"]["max_price"], {"prompt": 0.5, "completion": 2, "request": 0})
        self.assertFalse(body["provider"]["allow_fallbacks"])
        self.assertNotIn(b"private-label", request.data)
        self.assertNotIn(b"private-column", request.data)
        self.assertEqual(agents.usage["cost_usd"], 0.000024)
        self.assertEqual(agents.usage["requests_with_cost"], 1)
        self.assertEqual(agents.usage["openrouter_requests"], 1)

    def test_paid_request_is_blocked_for_unverified_or_incompatible_key_limits(self):
        allowed = {"limit": 25, "limit_reset": None, "limit_remaining": 20}
        for change, expected in (
            ({"limit": None}, "openrouter_project_key_limit_required"),
            ({"limit": 60}, "openrouter_project_key_limit_required"),
            ({"limit_reset": "monthly"}, "openrouter_project_key_limit_required"),
            ({"limit_remaining": .001}, "openrouter_budget_exhausted"),
            ({"is_management_key": True}, "openrouter_project_key_limit_required"),
        ):
            with self.subTest(change=change):
                agents = Agents(openrouter=True)
                payload = {"data": {**allowed, **change}}
                with patch("src.openrouter.urlopen", return_value=response(payload)):
                    with patch("src.agents.urlopen") as send:
                        plan = agents.plan(self.profile, {"approved": "One"}, 1)
                send.assert_not_called()
                self.assertEqual(plan, ["approved"])
                self.assertEqual(agents.usage["requests"], 0)
                self.assertEqual(agents.events[0]["reason"], expected)

    def test_missing_budget_stays_local_without_network(self):
        with patch.dict("os.environ", {"OPENROUTER_BUDGET_USD": ""}):
            with patch("src.openrouter.urlopen") as lookup, patch("src.agents.urlopen") as send:
                self.assertEqual(Agents(openrouter=True).plan(self.profile, {"approved": "One"}, 1), ["approved"])
        lookup.assert_not_called()
        send.assert_not_called()

    def test_legacy_openrouter_endpoint_also_checks_the_key(self):
        with patch.dict("os.environ", {"OPENAI_BASE_URL": API_URL}):
            with patch("src.openrouter.urlopen", return_value=response({"data": {"limit": None}})) as lookup:
                with patch("src.agents.urlopen") as send:
                    self.assertEqual(Agents(DEFAULT_MODEL).plan(self.profile, {"approved": "One"}, 1), ["approved"])
        lookup.assert_called_once()
        send.assert_not_called()

    def test_explicit_target_avoids_any_provider_request(self):
        with patch("src.openrouter.urlopen") as lookup, patch("src.agents.urlopen") as send:
            result = Agents(openrouter=True).requirements("Sage contact voraus", ["row_id", "contact"])
        self.assertEqual(result, {"target": "contact"})
        lookup.assert_not_called()
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
