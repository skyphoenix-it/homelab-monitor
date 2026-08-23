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

    def test_models_tab_has_native_sub_navigation(self):
        self.assertIn('id="ai-model-subnav"', self.html)
        for view in ("overview", "advisor", "operations", "library"):
            self.assertIn(f'data-ai-model-view="{view}"', self.html)
            self.assertIn(f'data-ai-model-panel="{view}"', self.html)
        self.assertIn("showAiModelView(AT_VIEW,true)", self.html)
        self.assertIn("hl_ai_model_view", self.html)

    def test_models_navigation_remains_visible_without_a_gpu(self):
        self.assertIn("document.querySelectorAll('[data-t=\"gpu\"]')", self.html)
        self.assertNotIn("['gpu','models'].forEach", self.html)
        self.assertIn("if(!gpuPresent && TAB==='gpu')", self.html)

    def test_advisor_is_evidence_backed_and_never_blends_metrics(self):
        self.assertIn("All READY", self.html)
        self.assertIn("Local only", self.html)
        self.assertIn("Subscription only", self.html)
        self.assertIn("QUALITY", self.html)
        self.assertIn("RELIABILITY", self.html)
        self.assertIn("PERFORMANCE", self.html)
        for state in ("NOT_TESTED", "DISPUTED", "STALE", "UNAVAILABLE"):
            self.assertIn(state, self.html)
        self.assertIn("isRankable?`<span class=\"at-bestfor\"", self.html)
        self.assertIn("item.status==='READY'", self.html)
        self.assertIn("candidate.performance", self.html)
        self.assertIn("Blind judges", self.html)
        self.assertIn("evidence.judgeScore", self.html)
        self.assertIn("Performance is reported separately and does not alter quality rank", self.html)
        self.assertIn("Recommendations never combine different suites, modes, hardware or harness cohorts", self.html)
        self.assertIn("atSetRoute(taskType,profileId,true)", self.html)
        self.assertIn("Open benchmark evidence", self.html)

    def test_operations_use_persistent_agentteam_contract(self):
        self.assertIn("/api/agentteam/operations?limit=100", self.html)
        self.assertIn("/api/agentteam/capacity?profileId=", self.html)
        self.assertIn("/api/agentteam/maintenance/", self.html)
        self.assertIn("idempotencyKey:'homelab-'", self.html)
        self.assertIn("AT_CAPACITY_STATES=['MEASURED_FIT','MEASURED_OFFLOAD','NOT_MEASURED','BLOCKED_ACTIVE_SESSION','RUNTIME_UNAVAILABLE']", self.html)
        self.assertIn("window.crypto.randomUUID", self.html)
        self.assertIn("model&&model.modelId", self.html)
        self.assertIn("Persistent queue", self.html)
        self.assertIn("Maintenance locks", self.html)
        self.assertIn("Active-session blockers", self.html)

    def test_only_visible_models_subsection_polls(self):
        self.assertIn("if(AT_VIEW==='overview')await loadAgentTeamModels(false)", self.html)
        self.assertIn("if(AT_VIEW==='advisor')await loadAgentTeamRecommendations(false)", self.html)
        self.assertIn("if(AT_VIEW==='operations')await loadAgentTeamOperations(false)", self.html)
        self.assertIn("if(AT_VIEW==='library'&&D)", self.html)
        self.assertIn("panel&&panel.contains(document.activeElement)", self.html)
        self.assertIn("atExpandedRemember(host)", self.html)
        self.assertIn("atWireExpanded(host)", self.html)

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

    def test_library_keeps_existing_inventory_and_history(self):
        start = self.html.index('id="ai-model-library"')
        end = self.html.index("<!-- ───────── Experiments / Runs", start)
        library = self.html[start:end]
        self.assertIn('id="registry-card"', library)
        self.assertIn('id="registry-body"', library)
        self.assertIn('id="modelsbody"', library)


if __name__ == "__main__":
    unittest.main()
