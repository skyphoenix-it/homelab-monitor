import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app
from backend.api import agentteam


def overview():
    return {
        "configured": True,
        "controlAvailable": True,
        "controlsReason": None,
        "summary": {"localProfiles": 1, "ready": 1, "loaded": 0, "busy": 0,
                    "offline": 0, "queuedRequests": 0},
        "resources": {"gpus": [], "ram": {}},
        "models": [{"profileId": "local-coder", "modelId": "coder-next",
                    "billingMode": "local", "ready": True}],
        "routes": [{"taskType": "coding", "profileId": "codex-native",
                    "fallbackProfileId": None, "fallbackAllowed": False}],
        "activity": {"sessions": [], "requests": [], "events": []},
    }


class TestAgentTeamModels(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.controls = patch.object(app, "ENABLE_CONTROLS", True)
        self.controls.start()

    def tearDown(self):
        patch.stopall()

    def test_inventory_is_wrapped_with_control_state(self):
        with patch.object(agentteam, "_agentteam_request", return_value=(200, overview())) as upstream:
            response = self.client.get("/api/agentteam/models")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["available"])
        self.assertTrue(body["controls_enabled"])
        self.assertEqual(body["models"][0]["profileId"], "local-coder")
        upstream.assert_called_once_with("GET", "/api/models/control")

    def test_inventory_degrades_without_fake_state(self):
        with patch.object(agentteam, "_agentteam_request",
                          side_effect=agentteam.AgentTeamBridgeError("AgentTeam is unavailable")):
            response = self.client.get("/api/agentteam/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {
            "available": False, "controls_enabled": True,
            "reason": "AgentTeam is unavailable",
        })

    def test_actions_are_gated_and_strict(self):
        with patch.object(app, "ENABLE_CONTROLS", False), \
             patch.object(agentteam, "_agentteam_request") as upstream:
            response = self.client.post("/api/agentteam/models/local-coder/actions",
                                        json={"action": "verify"})
        self.assertEqual(response.status_code, 403)
        upstream.assert_not_called()

        response = self.client.post("/api/agentteam/models/local-coder/actions",
                                    json={"action": "verify", "extra": True})
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/agentteam/models/bad;profile/actions",
                                    json={"action": "verify"})
        self.assertEqual(response.status_code, 400)

    def test_action_forwards_only_validated_payload(self):
        result = {"ok": True, "action": "set_context", "profileId": "local-coder",
                  "message": "done", "overview": overview()}
        with patch.object(agentteam, "_agentteam_request", return_value=(200, result)) as upstream:
            response = self.client.post("/api/agentteam/models/local-coder/actions",
                                        json={"action": "set_context", "context": 65536})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])
        upstream.assert_called_once_with(
            "POST", "/api/models/local-coder/actions",
            {"action": "set_context", "context": 65536}, timeout=900)

    def test_exact_route_forwards_without_fallback(self):
        with patch.object(agentteam, "_agentteam_request", return_value=(200, overview())) as upstream:
            response = self.client.put("/api/agentteam/routes/coding",
                                       json={"profileId": "local-coder"})
        self.assertEqual(response.status_code, 200)
        upstream.assert_called_once_with(
            "PUT", "/api/models/routes/coding", {"profileId": "local-coder"}, timeout=90)
        self.assertIsNone(response.get_json()["routes"][0]["fallbackProfileId"])

    def test_non_loopback_agentteam_url_is_rejected(self):
        for url in ("http://192.168.1.179:4310", "https://127.0.0.1:4310",
                    "http://user:secret@127.0.0.1:4310", "http://127.0.0.1:99999"):
            with self.subTest(url=url), patch.dict(os.environ, {"AGENTTEAM_URL": url}):
                with self.assertRaises(agentteam.AgentTeamBridgeError):
                    agentteam._target()

    def test_bridge_source_never_owns_the_router_admin_token(self):
        with open(agentteam.__file__, encoding="utf-8") as handle:
            source = handle.read()
        self.assertNotIn("AGENTTEAM_MODEL_ROUTER_ADMIN_TOKEN", source)


if __name__ == "__main__":
    unittest.main()
