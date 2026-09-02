"""Target-aware LLM Benchmark Lab routes and cooperative single-flight worker."""
from dataclasses import replace
import logging
import json
import os
import re
import socket
import threading
import time
import uuid

from flask import Blueprint, jsonify, request

from backend import bench
from backend.bench_targets import (
    LlamaSwapAdapter,
    OllamaAdapter,
    TargetConfigError,
    TargetError,
    adapter_for,
    load_target_specs,
)
from backend.db.repos import bench as bench_repo


bp = Blueprint("benchmarks", __name__)
HARNESS_VERSION = "2"
MAX_REQUEST_BYTES = 64 * 1024
MAX_MODEL_ID = 512
_AGENTTEAM_BINDING_FIELDS = {
    "runtime_profile_id", "runtime_snapshot_hash", "hardware_fingerprint",
    "context_window",
}
_AGENTTEAM_PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")

_JOB_LOCK = threading.Lock()
_JOB = {
    "active": False, "cancel": False, "run_ids": [], "models": [],
    "target_id": None, "current_model": None, "current_ctx": None,
    "current_repetition": None, "done_models": 0, "total_models": 0,
    "completed_measurements": 0, "total_measurements": 0,
    "started_at": None, "endpoint": None, "host": None, "error": None,
}
_RECONCILE_LOCK = threading.Lock()
_RECONCILED = False
_TARGET_CACHE_LOCK = threading.Lock()
_TARGET_CACHE = {"at": 0.0, "items": None, "key": None}

_BENCH_OLLAMA_IMAGE = os.environ.get("BENCH_OLLAMA_IMAGE", "ollama/ollama:latest")
_BENCH_OLLAMA_VOLUME = os.environ.get("BENCH_OLLAMA_VOLUME", "vol_ollama")
_BENCH_CONTAINER = "hlm-bench-ollama"


def _bench_enabled():
    return str(os.environ.get("BENCH_ENABLED", "true")).strip().lower() not in (
        "0", "false", "no", "off")


def _default_endpoint():
    import app as _app
    return _app.COPILOT_OLLAMA_URL


def _target_specs():
    import app as _app
    return load_target_specs(
        legacy_url=_app.COPILOT_OLLAMA_URL,
        legacy_enabled=_app.COPILOT_ENABLED,
    )


def _target_descriptions(force=False):
    specs = _target_specs()
    manifest = os.environ.get("BENCH_TARGETS_FILE", "/data/benchmark-targets.json")
    try:
        stamp = os.stat(manifest).st_mtime_ns
    except OSError:
        stamp = None
    key = (stamp, tuple((s.id, s.enabled, s.base_url, s.type) for s in specs))
    now = time.monotonic()
    with _TARGET_CACHE_LOCK:
        if (not force and _TARGET_CACHE["items"] is not None and
                _TARGET_CACHE["key"] == key and now - _TARGET_CACHE["at"] < 10):
            return specs, _targets_with_job_state(_TARGET_CACHE["items"])
    items = [adapter_for(spec).probe() for spec in specs]
    with _TARGET_CACHE_LOCK:
        _TARGET_CACHE.update(at=now, key=key,
                             items=json.loads(json.dumps(items)))
    return specs, _targets_with_job_state(items)


def _targets_with_job_state(items):
    items = json.loads(json.dumps(items))
    job = _job_snapshot()
    for item in items:
        if job.get("active") and job.get("target_id") == item["id"]:
            item["state"] = "RUNNING"
            item["reason"] = "A benchmark is currently running on this target."
    return items


def _reconcile_interrupted_once():
    global _RECONCILED
    if _RECONCILED:
        return
    import app as _app
    with _RECONCILE_LOCK:
        if _RECONCILED:
            return
        with _app.LOCK:
            bench_repo.reconcile_interrupted(int(time.time()), conn=_app.DB)
            quarantined = bench_repo.quarantine_invalid_token_timing(conn=_app.DB)
        if quarantined:
            print(f"bench: quarantined {quarantined} historical invalid timing run(s)",
                  flush=True)
        _RECONCILED = True


def _job_snapshot():
    with _JOB_LOCK:
        out = dict(_JOB)
    out.pop("cancel", None)
    return out


def _smi_snapshot():
    import app as _app
    if (_app.LATEST or {}).get("gpu_vendor") not in ("nvidia", "hybrid"):
        return ""
    try:
        return _app.smi(["--query-gpu=index,name,memory.used,memory.total,power.draw",
                         "--format=csv,noheader,nounits"]) or ""
    except Exception as exc:
        print(f"bench: nvidia snapshot unavailable: {exc}", flush=True)
        return ""


def _gpu_inventory():
    """Reuse the live vendor-aware collector; absent fields stay None."""
    import app as _app
    vendor = (_app.LATEST or {}).get("gpu_vendor")
    out = []
    for position, gpu in enumerate((_app.LATEST or {}).get("gpus") or []):
        out.append({
            "idx": gpu.get("idx", position),
            "device_id": gpu.get("bdf") or gpu.get("uuid") or str(gpu.get("idx", position)),
            "name": gpu.get("name"),
            "vendor": gpu.get("vendor") or vendor,
            "backend": gpu.get("driver") or ("amdgpu" if vendor == "amd" else None),
            "mem_used": gpu.get("mem_used") if "mem_used" in gpu else None,
            "mem_total": gpu.get("mem_total") if "mem_total" in gpu else None,
            "power_w": gpu.get("power") if "power" in gpu else None,
            "temp_c": gpu.get("temp") if "temp" in gpu else None,
            "unified_memory": bool(gpu.get("unified")) if "unified" in gpu else None,
        })
    return out


def _hardware_snapshot(target_spec=None):
    import app as _app
    host = _app._local_now_snapshot()
    hw = dict(host.get("hw") or {})
    if not hw:
        try:
            hw = _app._local_hw()
        except Exception:
            hw = {}
    ram_total = host.get("ram_total") or hw.get("ram_total")
    ram_used = host.get("ram_used")
    gpus = _gpu_inventory()
    backend = target_spec.backend if target_spec else None
    if backend:
        for gpu in gpus:
            gpu["inference_backend"] = backend
    attribution = []
    for proc in (_app.LATEST or {}).get("procs") or []:
        if (proc.get("vram") or proc.get("gtt") or proc.get("gpu")):
            attribution.append({k: proc.get(k) for k in
                                ("pid", "name", "container", "vram", "gtt", "gpu")})
    return {
        "hostname": socket.gethostname(),
        "cpu_model": hw.get("cpu_model"),
        "cpu_cores": hw.get("cores") or host.get("cores"),
        "system_ram_total_mb": ram_total,
        "system_ram_available_mb": (max(0, ram_total - ram_used)
                                    if isinstance(ram_total, (int, float)) and
                                    isinstance(ram_used, (int, float)) else None),
        "gpu_vendor": (_app.LATEST or {}).get("gpu_vendor"),
        "gpus": gpus,
        "process_attribution": attribution,
        "app_version": getattr(_app, "VERSION", None),
        "app_git_revision": os.environ.get("HLM_GIT_REVISION") or None,
    }


def _runtime_snapshot(adapter):
    snap = adapter.runtime_snapshot()
    for key in ("runtimeVersion", "containerImage", "containerDigest"):
        if adapter.spec.options.get(key) is not None:
            snap[{"runtimeVersion": "version", "containerImage": "container_image",
                  "containerDigest": "container_digest"}[key]] = adapter.spec.options[key]
    return snap


def _json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _cost_result(started, ended, hardware):
    """Return measured cost only when the existing collector had power telemetry."""
    import app as _app
    power_available = any(g.get("power_w") is not None for g in hardware.get("gpus") or [])
    power_available = power_available or (_app.LATEST or {}).get("cpu_power") is not None
    tariff = None
    try:
        ctx = _app._cost_ctx()
        tariff = {k: ctx.get(k) for k in
                  ("mode", "currency", "day", "night", "night_start", "night_end")}
    except Exception as exc:
        logging.debug("Benchmark tariff context is unavailable", exc_info=True)
        return None, None, None, None, {"source": "unavailable", "reason": str(exc)[:200]}
    if not power_available:
        return None, None, None, None, {
            "source": "unavailable", "reason": "hardware power telemetry is unavailable",
            "tariff": tariff, "window": "full-job-including-warmup"}
    try:
        with _app.LOCK:
            energy, cost, avg_w, _peak_util = _app._run_cost_window(
                _app.DB.cursor(), started, ended, ctx)
    except Exception as exc:
        logging.debug("Benchmark cost calculation failed", exc_info=True)
        return None, None, None, None, {
            "source": "unavailable", "reason": str(exc)[:200], "tariff": tariff}
    if not avg_w or not energy:
        return None, None, None, None, {
            "source": "unavailable", "reason": "no power samples covered the benchmark window",
            "tariff": tariff, "window": "full-job-including-warmup"}
    return energy, cost, avg_w, None, {
        "source": "homelab-cost-engine", "tariff": tariff,
        "window": "full-job-including-warmup", "started_at": started, "ended_at": ended}


# ── optional NVIDIA-only scratch Ollama ──────────────────────────────────────
def _free_port():
    sk = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]
    finally:
        sk.close()


def _docker_rm_bench_container():
    import app as _app
    try:
        _app._docker_req("DELETE", f"/containers/{_BENCH_CONTAINER}?force=1", timeout=20)
    except Exception as exc:
        print(f"bench: scratch cleanup failed: {exc}", flush=True)
    for _ in range(20):
        try:
            code, _ = _app._docker_req("GET", f"/containers/{_BENCH_CONTAINER}/json", timeout=5)
            if code == 404:
                return
        except Exception:
            logging.debug("Benchmark scratch-container status check failed", exc_info=True)
            return
        time.sleep(0.5)


def _ephemeral_ollama_up(devices, target_spec):
    import app as _app
    port = _free_port()
    _docker_rm_bench_container()
    body = {
        "Image": _BENCH_OLLAMA_IMAGE,
        "Env": [f"OLLAMA_HOST=127.0.0.1:{port}", "OLLAMA_MAX_LOADED_MODELS=1",
                "NVIDIA_DRIVER_CAPABILITIES=compute,utility"],
        "HostConfig": {
            "NetworkMode": "host", "Binds": [f"{_BENCH_OLLAMA_VOLUME}:/root/.ollama"],
            "AutoRemove": False,
            "DeviceRequests": [{"Driver": "nvidia", "DeviceIDs": [str(d) for d in devices],
                                "Capabilities": [["gpu"]]}],
        },
    }
    code, raw = _app._docker_req("POST", f"/containers/create?name={_BENCH_CONTAINER}",
                                 body=body, timeout=30)
    if code not in (200, 201):
        raise RuntimeError(f"scratch create failed HTTP {code}: {raw[:200].decode('utf-8', 'replace')}")
    cid = (json.loads(raw) or {}).get("Id")
    code, raw = _app._docker_req("POST", f"/containers/{cid}/start", timeout=30)
    if code not in (204, 304):
        _ephemeral_ollama_down(cid)
        raise RuntimeError(f"scratch start failed HTTP {code}: {raw[:200].decode('utf-8', 'replace')}")
    endpoint = f"http://127.0.0.1:{port}"
    for _ in range(80):
        try:
            probe = OllamaAdapter(replace(target_spec, base_url=endpoint))
            probe._json("/api/version", timeout=3)
            return cid, endpoint
        except TargetError:
            time.sleep(0.75)
    _ephemeral_ollama_down(cid)
    raise RuntimeError("scratch Ollama did not become ready")


def _ephemeral_ollama_down(cid):
    import app as _app
    try:
        _app._docker_req("DELETE", f"/containers/{cid}?force=1", timeout=30)
    except Exception as exc:
        print(f"bench: scratch teardown failed: {exc}", flush=True)


def _should_cancel():
    with _JOB_LOCK:
        return bool(_JOB["cancel"])


def _persist_point(run_id, point):
    import app as _app
    with _app.LOCK:
        bench_repo.insert_point(
            run_id, point.get("ctx"), point.get("num_gpu"), point.get("gen_tps"),
            point.get("prompt_tps"), point.get("load_ms"), point.get("ttft_ms"),
            point.get("total_ms"), point.get("eval_count"), point.get("prompt_eval_count"),
            point.get("vram_mb"), point.get("ram_offload_mb"), point.get("total_size_mb"),
            point.get("gpu_fraction"), point.get("fit"), _json(point.get("gpus") or []),
            point.get("ok"), point.get("err"), char_per_s=point.get("char_per_s"),
            timing_source=point.get("timing_source"), stats_json=_json(point.get("stats") or {}),
            context_mode=point.get("context_mode"), conn=_app.DB)
    with _JOB_LOCK:
        _JOB["current_ctx"] = point.get("ctx")


def _persist_repetition(run_id, row, point_map):
    import app as _app
    ctx_key = row.get("ctx")
    if ctx_key not in point_map:
        point_map[ctx_key] = len(point_map)
    raw = row.get("raw_timing")
    data = dict(row)
    data["raw_timing"] = _json(raw) if isinstance(raw, (dict, list)) else raw
    with _app.LOCK:
        bench_repo.insert_repetition(
            run_id, point_map[ctx_key], row.get("repetition") or 0,
            row.get("phase") or "measured", data, conn=_app.DB)
    if row.get("phase") == "measured":
        with _JOB_LOCK:
            _JOB["current_repetition"] = row.get("repetition")
            _JOB["completed_measurements"] += 1


def _execute(adapter, model, cfg, run_id):
    point_map = {}
    on_rep = lambda row: _persist_repetition(run_id, row, point_map)
    on_point = lambda point: _persist_point(run_id, point)
    if isinstance(adapter, OllamaAdapter):
        return bench.run_model_benchmark(
            model, cfg, adapter.generate_ollama, adapter.get_residency_payload,
            _smi_snapshot, on_point=on_point, on_repetition=on_rep,
            should_cancel=_should_cancel,
            meta={"ctx": adapter.get_runtime_context(model)})
    return bench.run_fixed_benchmark(
        model, cfg, adapter.generate, on_point=on_point, on_repetition=on_rep,
        should_cancel=_should_cancel, context_mode=adapter.spec.context_mode,
        runtime_context=adapter.get_runtime_context(model))


def _run_job(run_specs, cfg, target_spec, devices=None):
    import app as _app
    cid = None
    adapter = adapter_for(target_spec)
    if devices:
        try:
            cid, endpoint = _ephemeral_ollama_up(devices, target_spec)
            adapter = OllamaAdapter(replace(target_spec, base_url=endpoint))
        except Exception as exc:
            for spec in run_specs:
                with _app.LOCK:
                    bench_repo.finish_run(
                        spec["id"], "error", None, int(time.time()), None, None, None,
                        f"could not start GPU-pinned Ollama: {exc}"[:300], conn=_app.DB)
            with _JOB_LOCK:
                _JOB.update(active=False, error=str(exc)[:300])
            return
    try:
        for spec in run_specs:
            _run_one(spec, cfg, adapter)
    finally:
        if cid:
            _ephemeral_ollama_down(cid)
        with _JOB_LOCK:
            _JOB.update(active=False, current_model=None, current_ctx=None,
                        current_repetition=None)


def _run_one(spec, cfg, adapter):
    import app as _app
    run_id, model = spec["id"], spec["model"]
    if _should_cancel():
        with _app.LOCK:
            bench_repo.set_status(run_id, "canceled", ended_at=int(time.time()), conn=_app.DB)
        with _JOB_LOCK:
            _JOB["done_models"] += 1
        return
    with _JOB_LOCK:
        _JOB.update(current_model=model, current_ctx=None, current_repetition=None)
    started = int(time.time())
    with _app.LOCK:
        bench_repo.update_run("status=?,started_at=?", ["running", started, run_id], conn=_app.DB)
    try:
        points, summary = _execute(adapter, model, cfg, run_id)
        ended = int(time.time())
        runtime = _runtime_snapshot(adapter)
        hardware = spec["hardware"]
        summary.update({
            "target_id": adapter.spec.id,
            "adapter_type": adapter.adapter_type,
            "runtime": runtime,
            "hardware_backend": adapter.spec.backend or hardware.get("gpu_vendor"),
        })
        if isinstance(adapter, OllamaAdapter):
            landed = points[-1].get("gpus") if points else None
            summary["gpu_advice"] = bench.gpu_advice(landed, bench.parse_smi_gpus(_smi_snapshot()))
        energy, cost, avg_w, peak_w, cost_prov = _cost_result(started, ended, hardware)
        provenance = {
            "harness_version": HARNESS_VERSION,
            "app_git_revision": os.environ.get("HLM_GIT_REVISION") or None,
            "timing": summary.get("timing_source"),
            "cost": cost_prov,
            "measurement_window": {"started_at": started, "ended_at": ended},
        }
        canceled = _should_cancel()
        status = "canceled" if canceled else ("done" if summary.get("ok_points") else "error")
        error = None if status in ("done", "canceled") else "all measured repetitions failed"
        with _app.LOCK:
            bench_repo.finish_run(
                run_id, status, _json(summary), ended, energy, cost, avg_w, error,
                timing_source=summary.get("timing_source"), provenance=_json(provenance),
                peak_w=peak_w, runtime_version=runtime.get("version"), conn=_app.DB)
    except Exception as exc:
        with _app.LOCK:
            bench_repo.finish_run(run_id, "error", None, int(time.time()),
                                  None, None, None, str(exc)[:300], conn=_app.DB)
    finally:
        if isinstance(adapter, OllamaAdapter):
            adapter.unload(model)
        with _JOB_LOCK:
            _JOB["done_models"] += 1


# ── routes ───────────────────────────────────────────────────────────────────
@bp.route("/api/bench/targets")
def bench_targets():
    import app as _app
    _reconcile_interrupted_once()
    if not _bench_enabled():
        return jsonify({"enabled": False, "reachable": False, "targets": [],
                        "models": [], "gpus": [], "job": _job_snapshot()})
    try:
        _specs, targets = _target_descriptions()
    except TargetConfigError as exc:
        return jsonify({"enabled": True, "reachable": False, "targets": [],
                        "models": [], "gpus": _gpu_inventory(),
                        "manifest_error": str(exc), "job": _job_snapshot()})
    vendor = (_app.LATEST or {}).get("gpu_vendor")
    gpus = _gpu_inventory()
    flattened = []
    for target in targets:
        can_select = (target["type"] == "ollama" and vendor in ("nvidia", "hybrid") and
                      bool(gpus) and bool(_app.ENABLE_CONTROLS))
        target["capabilities"]["gpuDeviceSelection"] = can_select
        target["hardwareCapabilities"] = {
            "vendor": vendor, "backend": target.get("backend"),
            "gpuDeviceSelection": can_select,
            "residencyMetrics": target["capabilities"].get("residencyMetrics", False),
        }
        for model in target.get("models") or []:
            flat = dict(model)
            flat["target_id"] = target["id"]
            flattened.append(flat)
    return jsonify({
        "enabled": True,
        "reachable": any(t.get("ready") for t in targets),
        "targets": targets,
        "models": flattened,
        "gpus": gpus,
        "ctx_ladder": list(bench.DEFAULT_CTX_LADDER),
        "default_gen_tokens": bench.DEFAULT_GEN_TOKENS,
        "default_prompt_tokens": bench.DEFAULT_PROMPT_TOKENS,
        "default_repetitions": 3,
        "device_select": any(t["capabilities"].get("gpuDeviceSelection") for t in targets),
        "job": _job_snapshot(),
    })


@bp.route("/api/bench")
def bench_list():
    import app as _app
    _reconcile_interrupted_once()
    rng = request.args.get("range", "30d")
    span = _app.RANGES.get(rng, 2592000)
    now = int(time.time())
    since = 0 if span is None else now - span
    with _app.LOCK:
        rows = bench_repo.list_runs(
            since, now, model=request.args.get("model") or None,
            status=request.args.get("status") or None,
            target_id=request.args.get("target_id") or None, conn=_app.DB)
    ctx = _cost_ctx_safe()
    return jsonify({"range": rng, "currency": (ctx or {}).get("currency", "$"),
                    "runs": [_run_row_to_dict(row) for row in rows],
                    "job": _job_snapshot(), "enabled": _bench_enabled()})


@bp.route("/api/bench/<run_id>")
def bench_get(run_id):
    import app as _app
    _reconcile_interrupted_once()
    with _app.LOCK:
        row = bench_repo.get_run(run_id, conn=_app.DB)
        if not row:
            return jsonify({"error": "unknown benchmark"}), 404
        points = bench_repo.get_points(run_id, conn=_app.DB)
        repetitions = bench_repo.get_repetitions(run_id, conn=_app.DB)
    out = _run_row_to_dict(row)
    out["points"] = [_point_row_to_dict(point) for point in points]
    out["repetitions"] = [_repetition_row_to_dict(rep) for rep in repetitions]
    return jsonify(out)


@bp.route("/api/bench", methods=["POST"])
def bench_start():
    import app as _app
    _reconcile_interrupted_once()
    if not _bench_enabled():
        return jsonify({"ok": False, "error": "benchmarking is disabled (BENCH_ENABLED=0)"}), 400
    if request.content_length and request.content_length > MAX_REQUEST_BYTES:
        return jsonify({"ok": False, "error": "benchmark request is too large"}), 413
    with _JOB_LOCK:
        if _JOB["active"]:
            return jsonify({"ok": False, "error": "a benchmark is already running",
                            "job": _job_snapshot_unlocked()}), 409
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"ok": False, "error": "request body must be a JSON object"}), 400
    try:
        specs, targets = _target_descriptions(force=True)
    except TargetConfigError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    target_id = body.get("target_id")
    legacy_compat = not target_id and len(specs) == 1 and specs[0].legacy
    if legacy_compat:
        target_id = specs[0].id
    if not target_id:
        return jsonify({"ok": False, "error": "target_id is required"}), 400
    if not isinstance(target_id, str) or len(target_id) > 64:
        return jsonify({"ok": False, "error": "target_id must be a valid target ID"}), 400
    spec = next((item for item in specs if item.id == target_id), None)
    description = next((item for item in targets if item["id"] == target_id), None)
    if not spec:
        return jsonify({"ok": False, "error": f"unknown benchmark target: {target_id}"}), 400
    if not description or description.get("state") not in ("READY",):
        return jsonify({"ok": False, "error": (description or {}).get("reason") or
                        f"benchmark target {target_id} is unavailable"}), 400

    raw_models = body.get("models")
    if isinstance(raw_models, str):
        raw_models = [raw_models]
    if not isinstance(raw_models, list) or not raw_models:
        return jsonify({"ok": False, "error": "no models selected"}), 400
    available = {item["id"]: item for item in description.get("models") or []}
    models = []
    for value in raw_models:
        if not isinstance(value, str) or not value or len(value) > MAX_MODEL_ID:
            return jsonify({"ok": False, "error": "model IDs must be non-empty strings"}), 400
        if value not in available:
            return jsonify({"ok": False, "error":
                            f"model {value!r} is not available on target {target_id}"}), 400
        if value not in models:
            models.append(value)
    if len(models) > bench.MAX_MODELS_PER_JOB:
        return jsonify({"ok": False, "error": f"at most {bench.MAX_MODELS_PER_JOB} models are allowed"}), 400
    try:
        agentteam_bindings = _agentteam_bindings(body.get("agentteam_bindings"), models)
        repetitions = _bounded_int(body.get("repetitions"), 1 if legacy_compat else 3, 1, 20, "repetitions")
        gen_tokens = _bounded_int(body.get("gen_tokens"), bench.DEFAULT_GEN_TOKENS, 2, 2048, "gen_tokens")
        prompt_tokens = _bounded_int(body.get("prompt_tokens"), bench.DEFAULT_PROMPT_TOKENS, 8, 8192, "prompt_tokens")
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    capabilities = description.get("capabilities") or {}
    has_ctx = "ctx_list" in body
    raw_ctx = body.get("ctx_list")
    if has_ctx and not capabilities.get("perRequestContextControl"):
        return jsonify({"ok": False, "error":
                        "context sweep is unavailable because this target does not support per-request context control"}), 400
    ctx_list = None
    if has_ctx:
        if not isinstance(raw_ctx, list) or not raw_ctx:
            return jsonify({"ok": False, "error": "ctx_list must be a non-empty array"}), 400
        if len(raw_ctx) > bench.MAX_CTX_PER_MODEL:
            return jsonify({"ok": False, "error":
                            f"ctx_list allows at most {bench.MAX_CTX_PER_MODEL} values"}), 400
        parsed_ctx = []
        for value in raw_ctx:
            if isinstance(value, bool):
                return jsonify({"ok": False, "error": "context sizes must be integers"}), 400
            try:
                value = int(value)
            except (TypeError, ValueError):
                return jsonify({"ok": False, "error": "context sizes must be integers"}), 400
            if value < bench.MIN_CTX or value > bench.MAX_CTX:
                return jsonify({"ok": False, "error":
                                f"context sizes must be between {bench.MIN_CTX} and {bench.MAX_CTX}"}), 400
            parsed_ctx.append(value)
        ctx_list = bench.plan_ctx_list(parsed_ctx, None)
    raw_devices = body.get("devices") or []
    if raw_devices and not capabilities.get("gpuDeviceSelection"):
        return jsonify({"ok": False, "error":
                        "GPU device selection is unavailable for this target and hardware backend"}), 400
    devices = []
    if raw_devices:
        if not isinstance(raw_devices, list):
            raw_devices = [raw_devices]
        valid = {str(g["idx"]) for g in _gpu_inventory()}
        if any(str(item) not in valid for item in raw_devices):
            return jsonify({"ok": False, "error": "unknown GPU device"}), 400
        devices = sorted({int(item) for item in raw_devices})
    raw_num_gpu = body.get("num_gpu")
    try:
        num_gpu = (None if raw_num_gpu in (None, "", "auto") else
                   _bounded_int(raw_num_gpu, 0, 0, 999, "num_gpu"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if num_gpu is not None and spec.type != "ollama":
        return jsonify({"ok": False, "error": "GPU layer control is supported only by Ollama targets"}), 400

    cfg = {
        "target_id": target_id,
        "ctx_list": ctx_list,
        "gen_tokens": gen_tokens,
        "prompt_tokens": prompt_tokens,
        "repetitions": repetitions,
        "num_gpu": num_gpu,
        "devices": devices,
        "device_label": _device_label(devices, _gpu_inventory(), spec),
        "context_mode": spec.context_mode,
    }
    hardware = _hardware_snapshot(spec)
    target_snapshot = {
        "target": spec.public(), "capabilities": capabilities,
        "runtime": description.get("runtime"),
    }
    now = int(time.time())
    with _JOB_LOCK:
        if _JOB["active"]:
            return jsonify({"ok": False, "error": "a benchmark is already running",
                            "job": _job_snapshot_unlocked()}), 409
        per_model = repetitions * (len(ctx_list or []) if spec.context_mode == "per-request-configurable" else 1)
        if spec.context_mode == "per-request-configurable" and not ctx_list:
            per_model = repetitions * len(bench.DEFAULT_CTX_LADDER)
        _JOB.update({
            "active": True, "cancel": False, "run_ids": [], "models": models,
            "target_id": target_id, "current_model": None, "current_ctx": None,
            "current_repetition": None, "done_models": 0, "total_models": len(models),
            "completed_measurements": 0, "total_measurements": per_model * len(models),
            "started_at": now, "endpoint": spec.base_url, "host": "local", "error": None,
        })
    try:
        run_specs = []
        with _app.LOCK:
            for model in models:
                model_info = available[model]
                run_id = uuid.uuid4().hex
                runtime = description.get("runtime") or {}
                run_target_snapshot = dict(target_snapshot)
                if model in agentteam_bindings:
                    run_target_snapshot["agentteam_binding"] = dict(agentteam_bindings[model])
                metadata = {
                    "target_id": target_id,
                    "adapter_type": spec.type,
                    "model_display_name": model_info.get("displayName") or model,
                    "context_mode": spec.context_mode,
                    "timing_source": None,
                    "target_snapshot": _json(run_target_snapshot),
                    "hardware_snapshot": _json(hardware),
                    "provenance": _json({"harness_version": HARNESS_VERSION,
                                         "app_git_revision": os.environ.get("HLM_GIT_REVISION") or None}),
                    "runtime_version": runtime.get("version"),
                    "harness_version": HARNESS_VERSION,
                    "benchmark_mode": ("context-sweep" if spec.context_mode == "per-request-configurable"
                                       else "fixed-runtime"),
                    "repetitions": repetitions,
                }
                bench_repo.insert_run(
                    run_id, "local", spec.base_url, model,
                    model_info.get("family"), model_info.get("param_size"),
                    model_info.get("quant"), model_info.get("size_bytes"),
                    "queued", _json(cfg), _json(hardware.get("gpus") or []), now, None,
                    metadata=metadata, conn=_app.DB)
                run_specs.append({"id": run_id, "model": model, "hardware": hardware})
        with _JOB_LOCK:
            _JOB["run_ids"] = [item["id"] for item in run_specs]
        threading.Thread(target=_run_job, args=(run_specs, cfg, spec, devices), daemon=True).start()
    except Exception as exc:
        with _JOB_LOCK:
            _JOB["active"] = False
        print(f"bench: failed to launch job: {exc}", flush=True)
        return jsonify({"ok": False, "error": "failed to launch benchmark"}), 500
    return jsonify({"ok": True, "run_ids": [item["id"] for item in run_specs],
                    "job": _job_snapshot()})


@bp.route("/api/bench/cancel", methods=["POST"])
def bench_cancel():
    with _JOB_LOCK:
        if not _JOB["active"]:
            return jsonify({"ok": False, "error": "no benchmark running"}), 400
        _JOB["cancel"] = True
    return jsonify({"ok": True})


@bp.route("/api/bench/<run_id>", methods=["DELETE"])
def bench_delete(run_id):
    import app as _app
    with _JOB_LOCK:
        if _JOB["active"] and run_id in _JOB["run_ids"]:
            return jsonify({"ok": False, "error": "benchmark is running — cancel first"}), 409
    with _app.LOCK:
        removed = bench_repo.delete_run_with_points(run_id, conn=_app.DB)
    return jsonify({"ok": bool(removed)}) if removed else (jsonify(
        {"ok": False, "error": "unknown benchmark"}), 404)


# ── response and validation helpers ──────────────────────────────────────────
def _job_snapshot_unlocked():
    out = dict(_JOB)
    out.pop("cancel", None)
    return out


def _bounded_int(value, default, low, high, label):
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer between {low} and {high}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer between {low} and {high}") from exc
    if parsed < low or parsed > high:
        raise ValueError(f"{label} must be between {low} and {high}")
    return parsed


def _agentteam_bindings(value, models):
    """Validate optional exact-profile metadata without inferring identity.

    The benchmark runner can measure a target/model by itself, but it cannot
    truthfully infer which AgentTeam runtime snapshot requested that run.  A
    caller that owns that identity may bind selected models explicitly; the
    immutable binding is stored with the run snapshot and never contains
    credentials.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("agentteam_bindings must be an object keyed by selected model ID")
    unknown_models = set(value) - set(models)
    if unknown_models:
        raise ValueError("agentteam_bindings may reference only selected model IDs")
    bindings = {}
    for model, raw in value.items():
        if not isinstance(raw, dict) or set(raw) - _AGENTTEAM_BINDING_FIELDS:
            raise ValueError(f"agentteam binding for {model!r} contains unsupported fields")
        required = ("runtime_profile_id", "runtime_snapshot_hash", "hardware_fingerprint")
        if any(field not in raw for field in required):
            raise ValueError(f"agentteam binding for {model!r} is incomplete")
        profile_id = raw.get("runtime_profile_id")
        snapshot_hash = raw.get("runtime_snapshot_hash")
        fingerprint = raw.get("hardware_fingerprint")
        if not isinstance(profile_id, str) or not _AGENTTEAM_PROFILE_RE.fullmatch(profile_id):
            raise ValueError("runtime_profile_id must be a valid exact profile ID")
        if not isinstance(snapshot_hash, str) or not _SHA256_RE.fullmatch(snapshot_hash):
            raise ValueError("runtime_snapshot_hash must be a lowercase SHA-256 digest")
        if not isinstance(fingerprint, str) or not fingerprint.strip() or len(fingerprint) > 512:
            raise ValueError("hardware_fingerprint must be a non-empty string up to 512 characters")
        binding = {
            "runtime_profile_id": profile_id,
            "runtime_snapshot_hash": snapshot_hash,
            "hardware_fingerprint": fingerprint,
        }
        if raw.get("context_window") is not None:
            binding["context_window"] = _bounded_int(
                raw.get("context_window"), None, 1, 4_194_304, "context_window")
        bindings[model] = binding
    return bindings


def _device_label(devices, gpus, spec):
    if not devices:
        return spec.display_name
    by_idx = {int(g["idx"]): (g.get("name") or f"GPU {g['idx']}") for g in gpus}
    return " + ".join(by_idx.get(int(device), f"GPU {device}") for device in devices)


def _cost_ctx_safe():
    import app as _app
    try:
        return _app._cost_ctx()
    except Exception as exc:
        print(f"bench: cost context unavailable: {exc}", flush=True)
        return None


def _safe(value):
    try:
        return json.loads(value) if value else None
    except (TypeError, ValueError):
        return None


def _capacity_evidence(status, summary, target_snapshot, ended_at):
    """Return capacity only for measured, exactly bound residency evidence."""
    if status != "done" or not isinstance(summary, dict) or not isinstance(target_snapshot, dict):
        return None
    binding = target_snapshot.get("agentteam_binding")
    if not isinstance(binding, dict):
        return None
    profile_id = binding.get("runtime_profile_id")
    snapshot_hash = binding.get("runtime_snapshot_hash")
    fingerprint = binding.get("hardware_fingerprint")
    if (not isinstance(profile_id, str) or not _AGENTTEAM_PROFILE_RE.fullmatch(profile_id)
            or not isinstance(snapshot_hash, str) or not _SHA256_RE.fullmatch(snapshot_hash)
            or not isinstance(fingerprint, str) or not fingerprint.strip()):
        return None
    fit_value = summary.get("fit")
    if isinstance(fit_value, bool):
        fit = fit_value
    elif fit_value == "vram":
        fit = True
    elif fit_value in ("partial", "cpu"):
        fit = False
    else:
        return None
    device_mb = summary.get("vram_mb")
    offloaded_mb = summary.get("ram_offload_mb")
    if device_mb is None and offloaded_mb is None:
        return None
    if (device_mb is not None and (isinstance(device_mb, bool) or
                                   not isinstance(device_mb, (int, float)) or device_mb < 0)
            or offloaded_mb is not None and
            (isinstance(offloaded_mb, bool) or
             not isinstance(offloaded_mb, (int, float)) or offloaded_mb < 0)):
        return None
    measured_context = next((summary.get(key) for key in
                             ("recommended_ctx", "best_ctx", "runtime_context")
                             if isinstance(summary.get(key), int) and summary.get(key) > 0), None)
    bound_context = binding.get("context_window")
    if measured_context is not None and bound_context is not None and measured_context != bound_context:
        return None
    if not ended_at:
        return None
    return {
        "runtime_profile_id": profile_id,
        "runtime_snapshot_hash": snapshot_hash,
        "hardware_fingerprint": fingerprint,
        "context_window": measured_context or bound_context,
        "fit": fit,
        "offloaded_bytes": (round(offloaded_mb * 1_048_576)
                             if offloaded_mb is not None else None),
        "device_memory_bytes": (round(device_mb * 1_048_576)
                                if device_mb is not None else None),
        # The runner measures model offload, not total per-model system RAM.
        "ram_bytes": None,
        "measured_at": ended_at,
    }


def _run_row_to_dict(row):
    (run_id, host, endpoint, model, family, param_size, quant, size_bytes, status,
     config, summary, gpu, error, created_at, started_at, ended_at,
     energy_kwh, cost, avg_w, target_id, adapter_type, model_display_name,
     context_mode, timing_source, target_snapshot, hardware_snapshot, provenance,
     runtime_version, harness_version, benchmark_mode, repetitions, peak_w) = row
    target_id = target_id or "ollama-legacy"
    adapter_type = adapter_type or "ollama"
    context_mode = context_mode or "per-request-configurable"
    timing_source = timing_source or ("ollama-native" if adapter_type == "ollama" else "unavailable")
    parsed_summary = _safe(summary)
    parsed_target_snapshot = _safe(target_snapshot)
    if status == "invalid" and isinstance(parsed_summary, dict):
        # The raw repetition rows remain available from the detail endpoint,
        # but invalid historical measurements must never be rankable through
        # the list API, dashboard KPIs or read-only MCP summary tools.
        parsed_summary = dict(parsed_summary)
        for key in ("best_gen_tps", "best_prompt_tps", "characters_per_second",
                    "min_load_ms"):
            parsed_summary[key] = None
        parsed_summary["invalid"] = True
        parsed_summary["invalid_reason"] = error
    return {
        "id": run_id, "host": host, "endpoint": endpoint, "model": model,
        "model_display_name": model_display_name or model,
        "model_identity": f"{target_id}:{model}",
        "target_id": target_id, "adapter_type": adapter_type,
        "family": family, "param_size": param_size, "quant": quant,
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / 1073741824, 2) if size_bytes else None,
        "status": status, "config": _safe(config), "summary": parsed_summary,
        "gpu": _safe(gpu), "error": error, "created_at": created_at,
        "started_at": started_at, "ended_at": ended_at,
        "duration": ended_at - started_at if ended_at and started_at else None,
        "energy_kwh": energy_kwh, "cost": cost, "avg_w": avg_w, "peak_w": peak_w,
        "context_mode": context_mode, "timing_source": timing_source,
        "target_snapshot": parsed_target_snapshot,
        "hardware_snapshot": _safe(hardware_snapshot),
        "provenance": _safe(provenance), "runtime_version": runtime_version,
        "harness_version": harness_version or "legacy",
        "benchmark_mode": benchmark_mode or "legacy-context-sweep",
        "repetition_count": repetitions or 1,
        "capacity_evidence": _capacity_evidence(
            status, parsed_summary, parsed_target_snapshot, ended_at),
    }


def _point_row_to_dict(row):
    (ctx, num_gpu, gen_tps, prompt_tps, load_ms, ttft_ms, total_ms, eval_count,
     prompt_eval_count, vram_mb, ram_offload_mb, total_size_mb, gpu_fraction,
     fit, gpus, ok, error, char_per_s, timing_source, stats, context_mode) = row
    return {
        "ctx": ctx, "num_gpu": num_gpu, "gen_tps": gen_tps,
        "prompt_tps": prompt_tps, "characters_per_second": char_per_s,
        "load_ms": load_ms, "ttft_ms": ttft_ms, "total_ms": total_ms,
        "eval_count": eval_count, "prompt_eval_count": prompt_eval_count,
        "vram_mb": vram_mb, "ram_offload_mb": ram_offload_mb,
        "total_size_mb": total_size_mb, "gpu_fraction": gpu_fraction,
        "fit": fit, "gpus": _safe(gpus) or [], "ok": bool(ok), "err": error,
        "timing_source": timing_source or "ollama-native",
        "stats": _safe(stats) or {},
        "context_mode": context_mode or "per-request-configurable",
    }


def _repetition_row_to_dict(row):
    (point_index, repetition, phase, ctx, ok, error, gen_tps, prompt_tps,
     char_per_s, load_ms, ttft_ms, total_ms, generated_tokens, prompt_tokens,
     timing_source, raw_timing, started_at, ended_at) = row
    return {
        "point_index": point_index, "repetition": repetition, "phase": phase,
        "ctx": ctx, "ok": bool(ok), "error": error, "gen_tps": gen_tps,
        "prompt_tps": prompt_tps, "characters_per_second": char_per_s,
        "load_ms": load_ms, "ttft_ms": ttft_ms, "total_ms": total_ms,
        "generated_tokens": generated_tokens, "prompt_tokens": prompt_tokens,
        "timing_source": timing_source or "unavailable",
        "raw_timing": _safe(raw_timing), "started_at": started_at, "ended_at": ended_at,
    }
