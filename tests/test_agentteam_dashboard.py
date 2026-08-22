import os
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestAgentTeamDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "static", "dashboard.html"), encoding="utf-8") as handle:
            cls.html = handle.read()

    def test_models_tab_contains_agentteam_operations(self):
        self.assertIn('id="agentteam-model-card"', self.html)
        self.assertIn("Model operations", self.html)
        self.assertIn("AgentTeam · exact runtime profiles", self.html)
        self.assertIn("Exact-profile control", self.html)
        self.assertIn("loadAgentTeamModels(true)", self.html)
        self.assertIn("/api/agentteam/models/", self.html)
        self.assertIn("/api/agentteam/routes/", self.html)

    def test_model_controls_preserve_safety_copy(self):
        self.assertIn("No silent model substitution or paid-API fallback", self.html)
        self.assertIn("no substitution", self.html)
        self.assertIn("permits no substitution", self.html)
        self.assertIn("This cannot be undone", self.html)
        self.assertIn("document.hidden", self.html)

    def test_model_operations_reuse_native_dashboard_patterns(self):
        self.assertIn('class="card-h at-card-h"', self.html)
        self.assertIn('class="gpu-mini at-model', self.html)
        self.assertIn('class="gpu-chip at-resource"', self.html)
        self.assertIn('class="at-section"', self.html)
        self.assertNotIn('class="at-head"', self.html)
        self.assertNotIn('class="at-routing"', self.html)


if __name__ == "__main__":
    unittest.main()
