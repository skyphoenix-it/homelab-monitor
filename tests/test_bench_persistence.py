"""Benchmark schema upgrade, legacy compatibility and transactional cleanup."""
import json
import sqlite3
import time
import unittest

import app
from backend.db.repos import bench as repo


class TestBenchPersistence(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
            CREATE TABLE bench_runs(
              id TEXT PRIMARY KEY, host TEXT, endpoint TEXT, model TEXT NOT NULL,
              family TEXT, param_size TEXT, quant TEXT, size_bytes INTEGER,
              status TEXT NOT NULL, config TEXT, summary TEXT, gpu TEXT, error TEXT,
              created_at INTEGER NOT NULL, started_at INTEGER, ended_at INTEGER,
              energy_kwh REAL, cost REAL, avg_w REAL);
            CREATE TABLE bench_points(
              run_id TEXT NOT NULL, ctx INTEGER, num_gpu INTEGER,
              gen_tps REAL, prompt_tps REAL, load_ms REAL, ttft_ms REAL, total_ms REAL,
              eval_count INTEGER, prompt_eval_count INTEGER,
              vram_mb REAL, ram_offload_mb REAL, total_size_mb REAL, gpu_fraction REAL,
              fit TEXT, gpus TEXT, ok INTEGER, err TEXT);
            INSERT INTO bench_runs(id,model,status,created_at)
            VALUES('legacy','old-model','done',1);
        """)
        app._apply_schema_migrations(self.db)

    def tearDown(self):
        self.db.close()

    def test_legacy_row_survives_idempotent_upgrade(self):
        app._apply_schema_migrations(self.db)
        row = repo.get_run("legacy", conn=self.db)
        self.assertEqual(row[0], "legacy")
        columns = {item[1] for item in self.db.execute("PRAGMA table_info(bench_runs)")}
        self.assertIn("target_id", columns)
        self.assertIn("hardware_snapshot", columns)
        self.assertTrue(self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='bench_repetitions'").fetchone())

    def test_repetition_roundtrip_and_transactional_delete(self):
        now = int(time.time())
        repo.insert_run(
            "new", "local", "http://127.0.0.1:8091", "m", None, None, None, None,
            "running", "{}", "[]", now, now,
            metadata={"target_id": "swap", "adapter_type": "llama-swap",
                      "context_mode": "fixed-runtime", "repetitions": 3}, conn=self.db)
        repo.insert_point(
            "new", None, None, 10, None, None, 20, 100, 2, 3,
            None, None, None, None, None, "[]", True, None,
            timing_source="client-stream", stats_json="{}",
            context_mode="fixed-runtime", conn=self.db)
        repo.insert_repetition(
            "new", 0, 1, "measured",
            {"ok": True, "gen_tps": 10, "timing_source": "client-stream",
             "raw_timing": json.dumps({"usage": {"completion_tokens": 2}})}, conn=self.db)
        self.assertEqual(len(repo.get_repetitions("new", conn=self.db)), 1)
        self.assertEqual(repo.delete_run_with_points("new", conn=self.db), 1)
        self.assertFalse(repo.get_run("new", conn=self.db))
        self.assertEqual(repo.get_points("new", conn=self.db), [])
        self.assertEqual(repo.get_repetitions("new", conn=self.db), [])

    def test_running_rows_are_reconciled(self):
        now = int(time.time())
        repo.insert_run("stale", "local", "x", "m", None, None, None, None,
                        "running", "{}", "[]", now, now, conn=self.db)
        self.assertEqual(repo.reconcile_interrupted(now + 1, conn=self.db), 1)
        row = repo.get_run("stale", conn=self.db)
        self.assertEqual(row[8], "interrupted")
        self.assertIn("restarted", row[12])

    def test_one_token_historical_throughput_is_quarantined_without_data_loss(self):
        now = int(time.time())
        repo.insert_run(
            "bad-window", "local", "http://127.0.0.1:8091", "m",
            None, None, None, None, "done", "{}", "[]", now, now,
            metadata={"target_id": "swap", "adapter_type": "llama-swap",
                      "context_mode": "fixed-runtime", "repetitions": 2},
            conn=self.db)
        for repetition in (1, 2):
            repo.insert_repetition(
                "bad-window", 0, repetition, "measured",
                {"ok": True, "gen_tps": 1000000.0, "generated_tokens": 1,
                 "timing_source": "llama.cpp-native"}, conn=self.db)

        self.assertEqual(repo.quarantine_invalid_token_timing(conn=self.db), 1)
        row = repo.get_run("bad-window", conn=self.db)
        self.assertEqual(row[8], "invalid")
        self.assertIn("one-token", row[12])
        self.assertEqual(len(repo.get_repetitions("bad-window", conn=self.db)), 2)
        self.assertEqual(repo.quarantine_invalid_token_timing(conn=self.db), 0)

    def test_valid_multi_token_run_is_not_quarantined(self):
        now = int(time.time())
        repo.insert_run(
            "valid-window", "local", "http://127.0.0.1:8091", "m",
            None, None, None, None, "done", "{}", "[]", now, now,
            metadata={"target_id": "swap", "adapter_type": "llama-swap"},
            conn=self.db)
        repo.insert_repetition(
            "valid-window", 0, 1, "measured",
            {"ok": True, "gen_tps": 50.0, "generated_tokens": 32,
             "timing_source": "llama.cpp-native"}, conn=self.db)

        self.assertEqual(repo.quarantine_invalid_token_timing(conn=self.db), 0)
        self.assertEqual(repo.get_run("valid-window", conn=self.db)[8], "done")


if __name__ == "__main__":
    unittest.main()
