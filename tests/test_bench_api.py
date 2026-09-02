"""Benchmark API contract tests with a fake local llama-swap endpoint."""
import json
import os
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import app
from backend.api import benchmarks
from backend.db.repos import bench as bench_repo
from tests.test_bench_targets import FakeServer


class TestBenchAPI(unittest.TestCase):
    def setUp(self):
        self.fake = FakeServer().__enter__()
        self.temp = tempfile.TemporaryDirectory()
        self.manifest = os.path.join(self.temp.name, "targets.json")
        with open(self.manifest, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "targets": [{
                "id": "swap", "displayName": "llama-swap Vulkan",
                "type": "llama-swap", "baseUrl": self.fake.url,
                "enabled": True, "billing": "local",
                "contextControl": "fixed-runtime", "backend": "vulkan"
            }]}, handle)
        self.env = patch.dict(os.environ, {
            "BENCH_TARGETS_FILE": self.manifest,
            "BENCH_ENABLED": "true",
            "BENCH_ALLOW_REMOTE_TARGETS": "0",
        })
        self.env.start()
        self.old_db = app.DB
        self.old_latest = dict(app.LATEST)
        app.DB = sqlite3.connect(":memory:", check_same_thread=False)
        app._apply_schema_migrations(app.DB)
        app.LATEST.update({
            "gpu_avail": True, "gpu_vendor": "amd", "power": None,
            "gpus": [{"idx": 0, "name": "AMD Test", "mem_used": 100,
                      "mem_total": 1000, "power": None, "temp": 42}],
            "host": {"cores": 8, "ram_total": 16000, "ram_used": 4000,
                     "hw": {"cpu_model": "Test CPU", "cores": 8, "ram_total": 16000}},
        })
        with benchmarks._JOB_LOCK:
            benchmarks._JOB.update({
                "active": False, "cancel": False, "run_ids": [], "models": [],
                "target_id": None, "current_model": None, "current_ctx": None,
                "current_repetition": None, "done_models": 0, "total_models": 0,
                "completed_measurements": 0, "total_measurements": 0,
                "started_at": None, "endpoint": None, "host": None, "error": None,
            })
        benchmarks._RECONCILED = False
        benchmarks._TARGET_CACHE.update(at=0, items=None, key=None)
        self.client = app.app.test_client()

    def tearDown(self):
        deadline = time.time() + 3
        while time.time() < deadline:
            with benchmarks._JOB_LOCK:
                if not benchmarks._JOB["active"]:
                    break
            time.sleep(0.02)
        app.DB.close()
        app.DB = self.old_db
        app.LATEST.clear()
        app.LATEST.update(self.old_latest)
        self.env.stop()
        self.temp.cleanup()
        self.fake.__exit__(None, None, None)
        benchmarks._TARGET_CACHE.update(at=0, items=None, key=None)

    def test_targets_are_namespaced_and_amd_has_no_device_selection(self):
        response = self.client.get("/api/bench/targets")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["targets"][0]["state"], "READY")
        self.assertEqual(data["targets"][0]["models"][0]["identity"], "swap:same/model")
        self.assertFalse(data["targets"][0]["capabilities"]["gpuDeviceSelection"])
        self.assertEqual(data["gpus"][0]["vendor"], "amd")

    def test_amd_snapshot_never_calls_nvidia_smi(self):
        with patch.object(app, "smi", side_effect=AssertionError("nvidia-smi called")) as smi:
            self.assertEqual(benchmarks._smi_snapshot(), "")
        smi.assert_not_called()

    def test_exact_target_and_model_validation(self):
        self.assertEqual(self.client.post("/api/bench", json={"models": ["same/model"]}).status_code, 400)
        self.assertEqual(self.client.post("/api/bench", json={
            "target_id": "missing", "models": ["same/model"]}).status_code, 400)
        self.assertEqual(self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["similar/model"]}).status_code, 400)
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"], "ctx_list": [2048]})
        self.assertEqual(response.status_code, 400)
        self.assertIn("context sweep", response.get_json()["error"])
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"], "ctx_list": []})
        self.assertEqual(response.status_code, 400)
        self.assertIn("context sweep", response.get_json()["error"])

    def test_request_budgets_and_types_are_enforced(self):
        response = self.client.post("/api/bench", json={
            "target_id": ["swap"], "models": ["same/model"]})
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"], "repetitions": 21})
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"], "num_gpu": 1000})
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"], "gen_tokens": 1})
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/bench", data=b"{" + b" " * (benchmarks.MAX_REQUEST_BYTES + 1),
            content_type="application/json")
        self.assertEqual(response.status_code, 413)

    def test_run_persists_repetitions_and_unavailable_metrics(self):
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"],
            "repetitions": 2, "gen_tokens": 8, "prompt_tokens": 32})
        self.assertEqual(response.status_code, 200, response.get_json())
        run_id = response.get_json()["run_ids"][0]
        deadline = time.time() + 5
        while time.time() < deadline:
            with benchmarks._JOB_LOCK:
                if not benchmarks._JOB["active"]:
                    break
            time.sleep(0.02)
        detail = self.client.get("/api/bench/" + run_id)
        self.assertEqual(detail.status_code, 200)
        data = detail.get_json()
        self.assertEqual(data["status"], "done")
        self.assertEqual(data["target_id"], "swap")
        self.assertEqual(data["model_identity"], "swap:same/model")
        self.assertEqual(data["context_mode"], "fixed-runtime")
        self.assertEqual(data["timing_source"], "llama.cpp-native")
        self.assertEqual(len(data["repetitions"]), 3)  # warm-up + 2 official
        self.assertIsNone(data["energy_kwh"])
        self.assertIsNone(data["summary"]["max_fit_ctx"])
        self.assertIsNone(data["points"][0]["vram_mb"])
        listing = self.client.get("/api/bench?target_id=swap").get_json()
        self.assertEqual([row["id"] for row in listing["runs"]], [run_id])
        deleted = self.client.delete("/api/bench/" + run_id)
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.get("/api/bench/" + run_id).status_code, 404)

    def test_exact_agentteam_binding_emits_only_measured_capacity_evidence(self):
        binding = {
            "runtime_profile_id": "local-coder",
            "runtime_snapshot_hash": "a" * 64,
            "hardware_fingerprint": "aiserver-vulkan",
            "context_window": 131072,
        }
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"],
            "repetitions": 1, "gen_tokens": 8, "prompt_tokens": 32,
            "agentteam_bindings": {"same/model": binding},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        run_id = response.get_json()["run_ids"][0]
        deadline = time.time() + 5
        while time.time() < deadline:
            with benchmarks._JOB_LOCK:
                if not benchmarks._JOB["active"]:
                    break
            time.sleep(0.02)

        detail = self.client.get("/api/bench/" + run_id).get_json()
        self.assertEqual(detail["target_snapshot"]["agentteam_binding"], binding)
        # llama-swap does not currently expose residency, so identity alone is
        # deliberately insufficient to claim capacity.
        self.assertIsNone(detail["capacity_evidence"])

        measured = dict(detail["summary"])
        measured.update({
            "fit": "partial", "vram_mb": 12288, "ram_offload_mb": 2048,
            "runtime_context": 131072,
        })
        bench_repo.update_run(
            "summary=?", [json.dumps(measured), run_id], conn=app.DB)
        evidence = self.client.get("/api/bench/" + run_id).get_json()["capacity_evidence"]
        self.assertEqual(evidence, {
            "runtime_profile_id": "local-coder",
            "runtime_snapshot_hash": "a" * 64,
            "hardware_fingerprint": "aiserver-vulkan",
            "context_window": 131072,
            "fit": False,
            "offloaded_bytes": 2048 * 1024 * 1024,
            "device_memory_bytes": 12288 * 1024 * 1024,
            "ram_bytes": None,
            "measured_at": detail["ended_at"],
        })

    def test_agentteam_binding_validation_is_strict(self):
        base = {
            "target_id": "swap", "models": ["same/model"],
            "agentteam_bindings": {"same/model": {
                "runtime_profile_id": "local-coder",
                "runtime_snapshot_hash": "A" * 64,
                "hardware_fingerprint": "aiserver-vulkan",
            }},
        }
        response = self.client.post("/api/bench", json=base)
        self.assertEqual(response.status_code, 400)
        self.assertIn("lowercase SHA-256", response.get_json()["error"])
        base["agentteam_bindings"] = {"not-selected": {
            "runtime_profile_id": "local-coder",
            "runtime_snapshot_hash": "a" * 64,
            "hardware_fingerprint": "aiserver-vulkan",
        }}
        response = self.client.post("/api/bench", json=base)
        self.assertEqual(response.status_code, 400)
        self.assertIn("selected model IDs", response.get_json()["error"])

    def test_single_flight_conflict(self):
        with benchmarks._JOB_LOCK:
            benchmarks._JOB["active"] = True
        response = self.client.post("/api/bench", json={
            "target_id": "swap", "models": ["same/model"]})
        self.assertEqual(response.status_code, 409)
        with benchmarks._JOB_LOCK:
            benchmarks._JOB["active"] = False

    def test_invalid_historical_run_is_quarantined_and_unrankable(self):
        now = int(time.time())
        bench_repo.insert_run(
            "historical-bad", "local", self.fake.url, "same/model",
            None, None, None, None, "done", "{}", "[]", now, now,
            metadata={"target_id": "swap", "adapter_type": "llama-swap",
                      "context_mode": "fixed-runtime", "repetitions": 1},
            conn=app.DB)
        bench_repo.update_run(
            "summary=?", [json.dumps({"best_gen_tps": 1000000.0}), "historical-bad"],
            conn=app.DB)
        bench_repo.insert_repetition(
            "historical-bad", 0, 1, "measured",
            {"ok": True, "gen_tps": 1000000.0, "generated_tokens": 1,
             "timing_source": "llama.cpp-native"}, conn=app.DB)

        listing = self.client.get("/api/bench?target_id=swap").get_json()
        row = next(item for item in listing["runs"] if item["id"] == "historical-bad")
        self.assertEqual(row["status"], "invalid")
        self.assertIsNone(row["summary"]["best_gen_tps"])
        self.assertTrue(row["summary"]["invalid"])
        detail = self.client.get("/api/bench/historical-bad").get_json()
        self.assertEqual(detail["repetitions"][0]["gen_tps"], 1000000.0)
        self.assertIn("one-token", detail["error"])


if __name__ == "__main__":
    unittest.main()
