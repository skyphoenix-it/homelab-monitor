"""Target manifest, adapter and OpenAI streaming benchmark coverage."""
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from backend import bench
from backend.bench_targets import (
    LlamaSwapAdapter,
    OpenAICompatibleAdapter,
    TargetConfigError,
    TargetSpec,
    load_target_specs,
    validate_manifest,
)


class FakeTargetHandler(BaseHTTPRequestHandler):
    models_payload = {"object": "list", "data": [
        {"id": "same/model", "owned_by": "local", "status": {"value": "unloaded"}}
    ]}
    malformed_models = False
    generated = []

    def log_message(self, *_args):
        pass

    def _json(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")
        elif self.path == "/v1/models":
            if self.malformed_models:
                self._json(200, {"models": []})
            else:
                self._json(200, self.models_payload)
        elif self.path == "/running":
            self._json(200, {"running": ["same/model"]})
        elif self.path.startswith("/props?model="):
            self._json(200, {"default_generation_settings": {"n_ctx": 131072}})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.generated.append(body)
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        first = {"choices": [{"delta": {"reasoning_content": "hello"}}]}
        final = {"choices": [],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 2},
                 "timings": {"prompt_n": 11, "prompt_ms": 22,
                             "predicted_n": 2, "predicted_ms": 40}}
        self.wfile.write(("data: " + json.dumps(first) + "\n\n").encode())
        self.wfile.flush()
        time.sleep(0.01)
        self.wfile.write(("data: " + json.dumps(final) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class FakeServer:
    def __enter__(self):
        FakeTargetHandler.generated = []
        FakeTargetHandler.malformed_models = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeTargetHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class TestManifest(unittest.TestCase):
    def _payload(self, targets):
        return {"version": 1, "targets": targets}

    def test_duplicate_ids_rejected(self):
        target = {"id": "local", "type": "ollama", "baseUrl": "http://127.0.0.1:11434"}
        with self.assertRaisesRegex(TargetConfigError, "duplicate"):
            validate_manifest(self._payload([target, target]))

    def test_unknown_adapter_rejected(self):
        with self.assertRaisesRegex(TargetConfigError, "unknown adapter"):
            validate_manifest(self._payload([{
                "id": "x", "type": "cloud-magic", "baseUrl": "http://127.0.0.1:9"}]))

    def test_credentials_rejected(self):
        with self.assertRaisesRegex(TargetConfigError, "credentials"):
            validate_manifest(self._payload([{
                "id": "x", "type": "openai-compatible",
                "baseUrl": "http://user:pass@127.0.0.1:9"}]))

    def test_nested_api_key_is_rejected(self):
        with self.assertRaisesRegex(TargetConfigError, "credentials"):
            validate_manifest(self._payload([{
                "id": "x", "type": "openai-compatible",
                "baseUrl": "http://127.0.0.1:9",
                "headers": {"X-API-Key": "must-not-be-here"}}]))

    def test_remote_requires_opt_in_and_local_billing(self):
        payload = self._payload([{"id": "lan", "type": "openai-compatible",
                                 "baseUrl": "http://192.168.1.10:8080"}])
        with self.assertRaisesRegex(TargetConfigError, "BENCH_ALLOW_REMOTE_TARGETS"):
            validate_manifest(payload, allow_remote=False)
        self.assertEqual(validate_manifest(payload, allow_remote=True)[0].id, "lan")
        payload["targets"][0]["billing"] = "paid"
        with self.assertRaisesRegex(TargetConfigError, "billing=local"):
            validate_manifest(payload, allow_remote=True)

    def test_legacy_ollama_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            specs = load_target_specs(os.path.join(td, "missing.json"),
                                      legacy_url="http://127.0.0.1:11434")
        self.assertEqual(len(specs), 1)
        self.assertTrue(specs[0].legacy)
        self.assertEqual(specs[0].type, "ollama")

    def test_manifest_has_no_silent_ollama_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "targets.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(self._payload([{"id": "swap", "type": "llama-swap",
                                         "baseUrl": "http://127.0.0.1:8091"}]), handle)
            specs = load_target_specs(path)
        self.assertEqual([item.id for item in specs], ["swap"])


class TestAdapters(unittest.TestCase):
    def test_llama_swap_discovery_preserves_exact_identity(self):
        with FakeServer() as fake:
            spec = TargetSpec("swap", "llama-swap", "llama-swap", fake.url,
                              context_mode="fixed-runtime", backend="vulkan")
            target = LlamaSwapAdapter(spec).probe()
        self.assertEqual(target["state"], "READY")
        self.assertEqual(target["models"][0]["id"], "same/model")
        self.assertEqual(target["models"][0]["identity"], "swap:same/model")
        self.assertTrue(target["models"][0]["loaded"])
        self.assertFalse(target["capabilities"]["perRequestContextControl"])
        self.assertFalse(target["capabilities"]["gpuDeviceSelection"])
        self.assertTrue(target["capabilities"]["nativeTiming"])

    def test_llama_swap_reads_actual_runtime_context_from_props(self):
        with FakeServer() as fake:
            spec = TargetSpec("swap", "llama-swap", "llama-swap", fake.url,
                              context_mode="fixed-runtime", backend="vulkan")
            context = LlamaSwapAdapter(spec).get_runtime_context("same/model")
        self.assertEqual(context, 131072)

    def test_generic_model_payload_must_use_data_array(self):
        with FakeServer() as fake:
            FakeTargetHandler.malformed_models = True
            spec = TargetSpec("generic", "Generic", "openai-compatible", fake.url)
            target = OpenAICompatibleAdapter(spec).probe()
        self.assertEqual(target["state"], "INCOMPATIBLE")
        self.assertIn("data array", target["reason"])

    def test_streaming_uses_native_llamacpp_timing_and_ttft(self):
        with FakeServer() as fake:
            spec = TargetSpec("generic", "Generic", "openai-compatible", fake.url)
            result = OpenAICompatibleAdapter(spec).generate("same/model", "prompt", 8)
        self.assertEqual(result["timing_source"], "llama.cpp-native")
        self.assertEqual(result["gen_tps"], 50.0)
        self.assertEqual(result["prompt_tps"], 500.0)
        self.assertGreaterEqual(result["ttft_ms"], 0)
        self.assertEqual(FakeTargetHandler.generated[0]["model"], "same/model")
        self.assertEqual(FakeTargetHandler.generated[0]["stream_options"],
                         {"include_usage": True})


class TestGenericMethodology(unittest.TestCase):
    def test_missing_tokens_are_characters_per_second_not_fake_tps(self):
        result = bench.parse_openai_timing({}, "abcd", 10, 1010)
        self.assertIsNone(result["gen_tps"])
        self.assertEqual(result["char_per_s"], 4.0)

    def test_pathological_one_token_window_never_claims_token_throughput(self):
        result = bench.parse_openai_timing(
            {"timings": {"predicted_n": 1, "predicted_ms": 0.001,
                         "predicted_per_second": 0},
             "usage": {"completion_tokens": 1}},
            "x", 100, 200)
        self.assertIsNone(result["gen_tps"])
        self.assertEqual(result["char_per_s"], 10.0)
        self.assertEqual(result["timing_source"], "client-stream")

    def test_fixed_runtime_warmup_excluded_and_repetitions_preserved(self):
        calls, rows = [], []

        def generate(_model, prompt, _tokens):
            calls.append(prompt)
            value = 999 if prompt == "warm up" else 20 + len(calls)
            return {"gen_tps": value, "prompt_tps": None, "char_per_s": None,
                    "ttft_ms": 10, "total_ms": 100, "timing_source": "client-stream"}

        points, summary = bench.run_fixed_benchmark(
            "m", {"repetitions": 3, "gen_tokens": 8, "prompt_tokens": 32}, generate,
            on_repetition=rows.append, runtime_context=None)
        self.assertEqual(len(calls), 4)
        self.assertEqual([row["phase"] for row in rows].count("warmup"), 1)
        self.assertEqual(summary["repetitions"]["successful"], 3)
        self.assertNotEqual(points[0]["gen_tps"], 999)
        self.assertIsNone(summary["recommended_ctx"])

    def test_http_500_is_not_automatically_oom(self):
        self.assertFalse(bench._is_oom("HTTP 500 Internal Server Error"))
        self.assertTrue(bench._is_oom("HTTP 500 out of memory allocating KV cache"))


if __name__ == "__main__":
    unittest.main()
