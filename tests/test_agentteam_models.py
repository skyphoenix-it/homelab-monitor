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

    def test_recommendations_proxy_whitelists_query(self):
        payload = {"recommendations": [], "generatedAt": "2026-08-23T00:00:00Z"}
        with patch.object(agentteam, "_agentteam_request", return_value=(200, payload)) as upstream:
            response = self.client.get(
                "/api/agentteam/recommendations?suiteVersionId=SUITE-1&mode=controlled")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["available"])
        upstream.assert_called_once_with(
            "GET", "/api/benchmarks/recommendations?suiteVersionId=SUITE-1&mode=controlled")

        response = self.client.get("/api/agentteam/recommendations?scope=local")
        self.assertEqual(response.status_code, 400)
        response = self.client.get("/api/agentteam/recommendations?mode=blended")
        self.assertEqual(response.status_code, 400)

    def test_unavailable_recommendations_degrade_without_fake_data(self):
        with patch.object(agentteam, "_agentteam_request", return_value=(404, {"error": "not found"})):
            response = self.client.get("/api/agentteam/recommendations")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {
            "available": False,
            "controls_enabled": True,
            "reason": "AgentTeam endpoint is unavailable",
        })

    def test_campaign_and_trial_evidence_are_strict_read_only_proxies(self):
        with patch.object(agentteam, "_agentteam_request",
                          return_value=(200, {"campaign": {"id": "BCAMP-1"}})) as upstream:
            campaign = self.client.get("/api/agentteam/campaigns/BCAMP-1")
        self.assertEqual(campaign.status_code, 200)
        upstream.assert_called_once_with("GET", "/api/benchmarks/campaigns/BCAMP-1")

        with patch.object(agentteam, "_agentteam_request",
                          return_value=(200, {"trial": {"id": "BTRIAL-1"}})) as upstream:
            trial = self.client.get("/api/agentteam/trials/BTRIAL-1")
        self.assertEqual(trial.status_code, 200)
        upstream.assert_called_once_with("GET", "/api/benchmarks/trials/BTRIAL-1")

        for path in ("/api/agentteam/campaigns/bad%3Bid",
                     "/api/agentteam/trials/bad%3Bid",
                     "/api/agentteam/campaigns/BCAMP-1?extra=1"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 400)

    def test_operation_list_query_is_bounded(self):
        with patch.object(agentteam, "_agentteam_request",
                          return_value=(200, {"operations": []})) as upstream:
            response = self.client.get(
                "/api/agentteam/operations?state=RUNNING&profileId=local-coder&limit=25")
        self.assertEqual(response.status_code, 200)
        upstream.assert_called_once_with(
            "GET", "/api/models/operations?state=RUNNING&profileId=local-coder&limit=25")

        for query in ("limit=0", "limit=201", "limit=2.5", "state=ready",
                      "profileId=bad%3Bprofile", "extra=1", "limit=2&limit=3"):
            with self.subTest(query=query):
                response = self.client.get("/api/agentteam/operations?" + query)
                self.assertEqual(response.status_code, 400)

    def test_operation_create_forwards_only_exact_fields(self):
        result = {"ok": True, "operation": {"id": "OP-1", "state": "QUEUED"}}
        with patch.object(agentteam, "_agentteam_request", return_value=(202, result)) as upstream:
            response = self.client.post("/api/agentteam/operations", json={
                "idempotencyKey": "ui-20260823-1",
                "runtimeProfileId": "local-coder",
                "action": "set_context",
                "context": 65536,
            })
        self.assertEqual(response.status_code, 202)
        upstream.assert_called_once_with("POST", "/api/models/operations", {
            "idempotencyKey": "ui-20260823-1",
            "runtimeProfileId": "local-coder",
            "action": "set_context",
            "context": 65536,
        }, timeout=30)

        bad_bodies = (
            {},
            {"idempotencyKey": "key", "runtimeProfileId": "bad;profile", "action": "warm"},
            {"idempotencyKey": "key", "runtimeProfileId": "local-coder", "action": "warm", "context": 2},
            {"idempotencyKey": "key", "runtimeProfileId": "local-coder", "action": "verify", "extra": True},
        )
        for body in bad_bodies:
            with self.subTest(body=body):
                response = self.client.post("/api/agentteam/operations", json=body)
                self.assertEqual(response.status_code, 400)

    def test_operation_mutations_remain_controls_gated(self):
        with patch.object(app, "ENABLE_CONTROLS", False), \
             patch.object(agentteam, "_agentteam_request") as upstream:
            create = self.client.post("/api/agentteam/operations", json={
                "idempotencyKey": "key", "runtimeProfileId": "local-coder", "action": "warm",
            })
            cancel = self.client.post("/api/agentteam/operations/OP-1/cancel",
                                      json={"reason": "Operator requested cancellation"})
            maintenance = self.client.put("/api/agentteam/maintenance/swap",
                                          json={"locked": True, "reason": "Planned work"})
        self.assertEqual(create.status_code, 403)
        self.assertEqual(cancel.status_code, 403)
        self.assertEqual(maintenance.status_code, 403)
        upstream.assert_not_called()

    def test_operation_cancel_requires_exact_reason(self):
        with patch.object(agentteam, "_agentteam_request",
                          return_value=(200, {"ok": True})) as upstream:
            response = self.client.post("/api/agentteam/operations/OP-1/cancel",
                                        json={"reason": "No longer needed"})
        self.assertEqual(response.status_code, 200)
        upstream.assert_called_once_with(
            "POST", "/api/models/operations/OP-1/cancel",
            {"reason": "No longer needed"}, timeout=30)
        self.assertEqual(self.client.post(
            "/api/agentteam/operations/OP-1/cancel", json={"reason": ""}).status_code, 400)

    def test_capacity_requires_exact_profile_and_context(self):
        with patch.object(agentteam, "_agentteam_request",
                          return_value=(200, {"state": "FITS_NOW"})) as upstream:
            response = self.client.get(
                "/api/agentteam/capacity?profileId=local-coder&context=65536")
        self.assertEqual(response.status_code, 200)
        upstream.assert_called_once_with(
            "GET", "/api/models/capacity?profileId=local-coder&context=65536")
        self.assertEqual(self.client.get("/api/agentteam/capacity").status_code, 400)
        self.assertEqual(self.client.get(
            "/api/agentteam/capacity?profileId=local-coder&context=0").status_code, 400)

    def test_maintenance_is_group_scoped_and_strict(self):
        with patch.object(agentteam, "_agentteam_request",
                          return_value=(200, {"locked": False, "group": "swap"})) as upstream:
            read = self.client.get("/api/agentteam/maintenance/swap")
        self.assertEqual(read.status_code, 200)
        upstream.assert_called_once_with("GET", "/api/models/maintenance/swap")

        with patch.object(agentteam, "_agentteam_request",
                          return_value=(200, {"ok": True})) as upstream:
            update = self.client.put("/api/agentteam/maintenance/swap", json={
                "locked": True, "reason": "Planned model refresh",
            })
        self.assertEqual(update.status_code, 200)
        upstream.assert_called_once_with(
            "PUT", "/api/models/maintenance/swap",
            {"locked": True, "reason": "Planned model refresh"}, timeout=30)
        self.assertEqual(self.client.put(
            "/api/agentteam/maintenance/swap", json={"locked": 1, "reason": "x"}).status_code, 400)
        self.assertEqual(self.client.get("/api/agentteam/maintenance/bad%3Bgroup").status_code, 400)

    def test_bridge_source_never_owns_the_router_admin_token(self):
        with open(agentteam.__file__, encoding="utf-8") as handle:
            source = handle.read()
        self.assertNotIn("AGENTTEAM_MODEL_ROUTER_ADMIN_TOKEN", source)


if __name__ == "__main__":
    unittest.main()
