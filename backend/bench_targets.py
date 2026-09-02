"""Capability-driven Benchmark Lab targets.

Targets are configured in a credential-free JSON manifest and represented by
small adapters.  Provider-specific HTTP and metadata handling lives here so the
Flask routes and dashboard never guess capabilities from a model name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request


TARGET_TYPES = {"ollama", "llama-swap", "openai-compatible"}
DEFAULT_TARGETS_FILE = "/data/benchmark-targets.json"
TARGET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class TargetError(RuntimeError):
    """Base class for safe, user-displayable target failures."""


class TargetConfigError(TargetError):
    pass


class TargetUnavailable(TargetError):
    pass


class TargetCompatibilityError(TargetError):
    pass


class TargetHTTPError(TargetError):
    def __init__(self, status, body=""):
        self.status = int(status)
        self.body = str(body or "")[:500]
        super().__init__(f"HTTP {self.status}: {self.body or 'request failed'}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect())


def _truthy(value):
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _is_loopback(hostname):
    host = (hostname or "").strip().lower().rstrip(".")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def sanitize_base_url(value, allow_remote=False, billing=None):
    """Validate a target URL and return a secret-free canonical endpoint."""
    raw = str(value or "").strip()
    try:
        parsed = urllib.parse.urlsplit(raw)
        _ = parsed.port  # validates malformed/out-of-range ports
    except (TypeError, ValueError) as exc:
        raise TargetConfigError(f"malformed baseUrl: {exc}") from exc
    if parsed.scheme not in ("http", "https"):
        raise TargetConfigError("baseUrl must use http or https")
    if not parsed.hostname:
        raise TargetConfigError("baseUrl must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise TargetConfigError("credentials are not allowed in baseUrl")
    if parsed.query or parsed.fragment:
        raise TargetConfigError("baseUrl must not include a query or fragment")
    if parsed.path not in ("", "/"):
        raise TargetConfigError("baseUrl must point to the server root")
    if not _is_loopback(parsed.hostname):
        if not allow_remote:
            raise TargetConfigError(
                "LAN or remote benchmark targets require BENCH_ALLOW_REMOTE_TARGETS=1")
        if str(billing or "local").lower() != "local":
            raise TargetConfigError("remote benchmark targets must declare billing=local")
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host + ((f":{parsed.port}") if parsed.port else "")
    return urllib.parse.urlunsplit((parsed.scheme, netloc, "", "", ""))


def _reject_credentials(target):
    forbidden = {"apikey", "authorization", "bearer", "credential",
                 "credentials", "password", "secret", "token"}
    target_id = target.get("id", "?") if isinstance(target, dict) else "?"

    def visit(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
                credential_key = (normalized in forbidden or normalized.endswith(
                    ("apikey", "authorization", "password", "secret", "credential", "credentials")))
                if credential_key and nested not in (None, "", False):
                    raise TargetConfigError(
                        f"credentials are not allowed in target {target_id}")
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(target)


@dataclass(frozen=True)
class TargetSpec:
    id: str
    display_name: str
    type: str
    base_url: str
    enabled: bool = True
    billing: str = "local"
    context_mode: str = "unknown"
    runtime_context: int | None = None
    backend: str | None = None
    options: dict = field(default_factory=dict)
    legacy: bool = False

    def public(self):
        return {
            "id": self.id,
            "displayName": self.display_name,
            "type": self.type,
            "baseUrl": self.base_url,
            "enabled": self.enabled,
            "billing": self.billing,
            "contextControl": self.context_mode,
            "runtimeContext": self.runtime_context,
            "backend": self.backend,
            "legacy": self.legacy,
        }


def validate_manifest(payload, allow_remote=False):
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise TargetConfigError("benchmark target manifest must have version 1")
    raw_targets = payload.get("targets")
    if not isinstance(raw_targets, list):
        raise TargetConfigError("benchmark target manifest targets must be a list")
    specs, seen = [], set()
    for index, raw in enumerate(raw_targets):
        if not isinstance(raw, dict):
            raise TargetConfigError(f"target {index + 1} must be an object")
        _reject_credentials(raw)
        target_id = str(raw.get("id") or "").strip()
        if not TARGET_ID_RE.fullmatch(target_id):
            raise TargetConfigError(f"invalid target id: {target_id or '<empty>'}")
        if target_id in seen:
            raise TargetConfigError(f"duplicate target id: {target_id}")
        seen.add(target_id)
        adapter_type = str(raw.get("type") or "").strip().lower()
        if adapter_type not in TARGET_TYPES:
            raise TargetConfigError(f"unknown adapter type for {target_id}: {adapter_type or '<empty>'}")
        billing = str(raw.get("billing") or "local").strip().lower()
        base_url = sanitize_base_url(raw.get("baseUrl"), allow_remote, billing)
        context_mode = str(raw.get("contextControl") or
                           ("per-request-configurable" if adapter_type == "ollama" else "unknown"))
        if context_mode not in ("per-request-configurable", "fixed-runtime", "unknown"):
            raise TargetConfigError(f"invalid contextControl for {target_id}")
        runtime_context = raw.get("runtimeContext")
        if runtime_context is not None:
            try:
                runtime_context = int(runtime_context)
            except (TypeError, ValueError) as exc:
                raise TargetConfigError(f"runtimeContext for {target_id} must be an integer") from exc
            if runtime_context < 256 or runtime_context > 4_194_304:
                raise TargetConfigError(f"runtimeContext for {target_id} is outside safe limits")
        specs.append(TargetSpec(
            id=target_id,
            display_name=str(raw.get("displayName") or target_id)[:128],
            type=adapter_type,
            base_url=base_url,
            enabled=bool(raw.get("enabled", True)),
            billing=billing,
            context_mode=context_mode,
            runtime_context=runtime_context,
            backend=(str(raw.get("backend"))[:64] if raw.get("backend") else None),
            options={k: v for k, v in raw.items() if k not in {
                "id", "displayName", "type", "baseUrl", "enabled", "billing",
                "contextControl", "runtimeContext", "backend"}},
        ))
    return specs


def load_target_specs(path=None, legacy_url="http://127.0.0.1:11434",
                      legacy_enabled=True, allow_remote=None):
    path = path or os.environ.get("BENCH_TARGETS_FILE", DEFAULT_TARGETS_FILE)
    allow_remote = (_truthy(os.environ.get("BENCH_ALLOW_REMOTE_TARGETS"))
                    if allow_remote is None else bool(allow_remote))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return [TargetSpec(
            id="ollama-legacy", display_name="Ollama", type="ollama",
            base_url=sanitize_base_url(legacy_url, allow_remote, "local"),
            enabled=bool(legacy_enabled), context_mode="per-request-configurable",
            legacy=True)]
    except (OSError, ValueError) as exc:
        raise TargetConfigError(f"cannot read benchmark target manifest: {exc}") from exc
    return validate_manifest(payload, allow_remote=allow_remote)


def _decode_json(raw, context):
    if len(raw) > MAX_RESPONSE_BYTES:
        raise TargetCompatibilityError(f"{context} response is too large")
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, TypeError) as exc:
        raise TargetCompatibilityError(f"{context} returned malformed JSON") from exc


class BenchmarkTargetAdapter:
    adapter_type = "unknown"

    def __init__(self, spec: TargetSpec):
        self.spec = spec
        self.last_server_header = None

    def capabilities(self):
        return {
            "modelDiscovery": True,
            "generation": True,
            "streaming": False,
            "nativeTiming": False,
            "runtimeContextDiscovery": self.spec.runtime_context is not None,
            "perRequestContextControl": self.spec.context_mode == "per-request-configurable",
            "residencyMetrics": False,
            "unload": False,
            "gpuDeviceSelection": False,
        }

    def _url(self, path):
        return self.spec.base_url.rstrip("/") + path

    def _open(self, path, method="GET", payload=None, timeout=8, headers=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req_headers = {"Accept": "application/json"}
        if payload is not None:
            req_headers["Content-Type"] = "application/json"
        req_headers.update(headers or {})
        req = urllib.request.Request(self._url(path), data=data, headers=req_headers, method=method)
        try:
            response = _OPENER.open(req, timeout=timeout)
            self.last_server_header = response.headers.get("Server")
            return response
        except urllib.error.HTTPError as exc:
            body = exc.read(2048).decode("utf-8", "replace")
            raise TargetHTTPError(exc.code, body) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TargetUnavailable(
                "Target endpoint is unreachable. Start or reconnect the configured local runtime."
            ) from exc

    def _json(self, path, method="GET", payload=None, timeout=8):
        with self._open(path, method=method, payload=payload, timeout=timeout) as response:
            return _decode_json(response.read(MAX_RESPONSE_BYTES + 1), path)

    def probe(self):
        if not self.spec.enabled:
            return self.describe("DISABLED", "Target is disabled in the benchmark manifest.", [])
        try:
            models = self.list_models()
            if not models:
                return self.describe("INCOMPATIBLE", "Target returned no benchmarkable models.", [])
            return self.describe("READY", f"{self.spec.display_name} is ready with {len(models)} models.", models)
        except TargetCompatibilityError as exc:
            return self.describe("INCOMPATIBLE", str(exc), [])
        except TargetError as exc:
            return self.describe("UNAVAILABLE", str(exc), [])

    def describe(self, state, reason, models):
        out = self.spec.public()
        out.update({
            "state": state,
            "ready": state == "READY",
            "reason": reason,
            "capabilities": self.capabilities(),
            "models": models,
            "runtime": self.runtime_snapshot(),
        })
        return out

    def list_models(self):
        raise NotImplementedError

    def get_model_metadata(self, model_id):
        return {}

    def get_runtime_context(self, model_id):
        return self.spec.runtime_context

    def get_residency(self, model_id):
        return None

    def runtime_snapshot(self):
        snapshot = {
            "adapter": self.adapter_type,
            "endpoint": self.spec.base_url,
            "server": self.last_server_header,
            "backend": self.spec.backend,
            "version": self.spec.options.get("runtimeVersion"),
        }
        if self.spec.options.get("containerImage") is not None:
            snapshot["container_image"] = self.spec.options["containerImage"]
        if self.spec.options.get("containerDigest") is not None:
            snapshot["container_digest"] = self.spec.options["containerDigest"]
        return snapshot

    def unload(self, model_id):
        return False


class OllamaAdapter(BenchmarkTargetAdapter):
    adapter_type = "ollama"

    def capabilities(self):
        out = super().capabilities()
        out.update({
            "streaming": False,
            "nativeTiming": True,
            "runtimeContextDiscovery": True,
            "perRequestContextControl": True,
            "residencyMetrics": True,
            "unload": True,
            "gpuDeviceSelection": True,
        })
        return out

    def list_models(self):
        tags = self._json("/api/tags", timeout=5)
        if not isinstance(tags, dict) or not isinstance(tags.get("models"), list):
            raise TargetCompatibilityError("Ollama /api/tags response is incompatible")
        try:
            resident = self._json("/api/ps", timeout=5)
        except TargetError:
            resident = {}
        loaded = {m.get("name") or m.get("model") for m in (resident.get("models") or [])}
        out = []
        for item in tags["models"]:
            model_id = item.get("name") or item.get("model")
            if not model_id:
                continue
            details = item.get("details") or {}
            size = item.get("size")
            out.append({
                "id": str(model_id), "name": str(model_id),
                "displayName": str(model_id), "owner": "ollama",
                "loaded": model_id in loaded,
                "family": details.get("family"),
                "param_size": details.get("parameter_size"),
                "quant": details.get("quantization_level"),
                "size_bytes": size if isinstance(size, int) else None,
                "size_gb": round(size / 1073741824, 2) if isinstance(size, int) else None,
                "identity": f"{self.spec.id}:{model_id}",
            })
        return out

    def get_model_metadata(self, model_id):
        try:
            return self._json("/api/show", method="POST", payload={"model": model_id}, timeout=8)
        except TargetError:
            return {}

    def get_runtime_context(self, model_id):
        metadata = self.get_model_metadata(model_id)
        for key, value in (metadata.get("model_info") or {}).items():
            if str(key).endswith(".context_length"):
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None
        return None

    def generate_ollama(self, model, prompt, num_ctx, num_predict, num_gpu, keep_alive):
        options = {"num_ctx": int(num_ctx), "num_predict": int(num_predict), "temperature": 0}
        if num_gpu is not None:
            options["num_gpu"] = int(num_gpu)
        return self._json("/api/generate", method="POST", timeout=_timeout_for_context(num_ctx),
                          payload={"model": model, "prompt": prompt, "stream": False,
                                   "keep_alive": keep_alive, "options": options})

    def get_residency_payload(self):
        try:
            return self._json("/api/ps", timeout=6)
        except TargetError:
            return {}

    def unload(self, model_id):
        try:
            self._json("/api/generate", method="POST", timeout=30,
                       payload={"model": model_id, "prompt": "", "stream": False, "keep_alive": 0})
            return True
        except TargetError:
            return False


class OpenAICompatibleAdapter(BenchmarkTargetAdapter):
    adapter_type = "openai-compatible"

    def capabilities(self):
        out = super().capabilities()
        out.update({
            "streaming": True,
            # Exact usage counts may be available, but a generic OpenAI server
            # does not promise provider-native timing metadata.
            "nativeTiming": False,
            "runtimeContextDiscovery": self.spec.runtime_context is not None,
            "perRequestContextControl": False,
            "residencyMetrics": False,
            "unload": False,
            "gpuDeviceSelection": False,
        })
        return out

    def list_models(self):
        payload = self._json("/v1/models", timeout=6)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise TargetCompatibilityError("/v1/models must return a data array")
        out = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                raise TargetCompatibilityError("/v1/models contains an invalid model entry")
            model_id = item["id"]
            status = item.get("status") or {}
            status_value = status.get("value") if isinstance(status, dict) else status
            loaded = item.get("loaded")
            if loaded is None and status_value:
                loaded = str(status_value).lower() in ("loaded", "running", "ready")
            out.append({
                "id": model_id,
                "name": model_id,
                "displayName": str(item.get("display_name") or item.get("name") or model_id),
                "owner": item.get("owned_by"),
                "loaded": loaded if isinstance(loaded, bool) else None,
                "metadata": {k: v for k, v in item.items() if k not in {"id"}},
                "identity": f"{self.spec.id}:{model_id}",
            })
        return out

    def generate(self, model_id, prompt, gen_tokens, timeout=300):
        preferred = str(self.spec.options.get("generationPath") or "auto")
        paths = ([preferred] if preferred in ("/v1/chat/completions", "/v1/completions")
                 else ["/v1/chat/completions", "/v1/completions"])
        last = None
        for path in paths:
            try:
                return self._stream_generation(path, model_id, prompt, gen_tokens, timeout)
            except TargetHTTPError as exc:
                last = exc
                if exc.status not in (404, 405):
                    raise
        raise TargetCompatibilityError(
            f"no supported OpenAI generation endpoint ({last})")

    def _stream_generation(self, path, model_id, prompt, gen_tokens, timeout):
        is_chat = path.endswith("chat/completions")
        payload = {
            "model": model_id,
            "temperature": 0,
            "max_tokens": int(gen_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.spec.options.get("supportsSeed", True):
            payload["seed"] = 42
        if is_chat:
            payload["messages"] = [{"role": "user", "content": prompt}]
        else:
            payload["prompt"] = prompt
        seed_supported = "seed" in payload
        usage_stream_supported = True
        while True:
            try:
                result = self._read_stream(path, payload, is_chat, timeout)
                result.setdefault("request", {}).update({
                    "seed_supported": seed_supported,
                    "usage_stream_supported": usage_stream_supported,
                })
                return result
            except TargetHTTPError as exc:
                body = exc.body.lower()
                if exc.status == 400 and "seed" in body and "seed" in payload:
                    payload.pop("seed", None)
                    seed_supported = False
                    continue
                if (exc.status == 400 and "stream_options" in body and
                        "stream_options" in payload):
                    payload.pop("stream_options", None)
                    usage_stream_supported = False
                    continue
                if exc.status == 400 and "stream" in body:
                    payload["stream"] = False
                    payload.pop("stream_options", None)
                    result = self._read_nonstream(path, payload, is_chat, timeout)
                    result.setdefault("request", {}).update({
                        "seed_supported": seed_supported,
                        "usage_stream_supported": False,
                    })
                    return result
                raise

    def _read_stream(self, path, payload, is_chat, timeout):
        started_wall, started = time.time(), time.monotonic()
        content, first_at, final_payload, chunks = [], None, {}, 0
        with self._open(path, method="POST", payload=payload, timeout=timeout,
                        headers={"Accept": "text/event-stream"}) as response:
            ctype = (response.headers.get("Content-Type") or "").lower()
            if "json" in ctype and "event-stream" not in ctype:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
                payload = _decode_json(raw, path)
                choices = payload.get("choices") or []
                choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                text = (((choice.get("message") or {}).get("content")
                         if is_chat else choice.get("text")) or "")
                result = self._measurement_from_payload(
                    payload, text, started_wall, started, None, time.monotonic())
                result["request"] = {"path": path, "temperature": 0,
                                     "seed": payload.get("seed"), "stream": True,
                                     "server_streamed": False}
                return result
            for raw_line in response:
                if len(raw_line) > 1024 * 1024:
                    raise TargetCompatibilityError("stream chunk is too large")
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError as exc:
                    raise TargetCompatibilityError("generation stream returned malformed JSON") from exc
                chunks += 1
                # Some servers put native timings on the last content chunk and
                # exact usage on a following empty chunk.  Merge top-level
                # evidence instead of losing whichever one arrived first.
                final_payload.update(chunk)
                choices = chunk.get("choices") or []
                choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                if is_chat:
                    delta = choice.get("delta") or {}
                    # Reasoning models may stream visible/hidden thinking tokens
                    # before ordinary `content`.  They still count toward the
                    # provider's generated tokens, so the first non-empty
                    # reasoning fragment is the truthful first-token event.
                    piece = (delta.get("content") or delta.get("reasoning_content") or
                             delta.get("reasoning"))
                else:
                    piece = choice.get("text")
                if isinstance(piece, str) and piece:
                    if first_at is None:
                        first_at = time.monotonic()
                    content.append(piece)
        ended = time.monotonic()
        result = self._measurement_from_payload(
            final_payload, "".join(content), started_wall, started, first_at, ended)
        result["stream_chunks"] = chunks
        result["request"] = {"path": path, "temperature": 0,
                             "seed": payload.get("seed"), "seed_supported": "seed" in payload,
                             "stream": True}
        return result

    def _read_nonstream(self, path, payload, is_chat, timeout):
        started_wall, started = time.time(), time.monotonic()
        response = self._json(path, method="POST", payload=payload, timeout=timeout)
        ended = time.monotonic()
        choices = response.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        text = ((choice.get("message") or {}).get("content") if is_chat else choice.get("text")) or ""
        result = self._measurement_from_payload(response, text, started_wall, started, None, ended)
        result["request"] = {"path": path, "temperature": 0, "seed": payload.get("seed"),
                             "seed_supported": "seed" in payload, "stream": False}
        return result

    @staticmethod
    def _measurement_from_payload(payload, text, started_wall, started, first_at, ended):
        from backend import bench
        total_ms = max(0.0, (ended - started) * 1000.0)
        ttft_ms = ((first_at - started) * 1000.0) if first_at is not None else None
        timing = bench.parse_openai_timing(payload, text, ttft_ms, total_ms)
        timing.update({
            "started_at": started_wall,
            "ended_at": started_wall + ((ended - started)),
            "raw_timing": bench.extract_timing_metadata(payload),
        })
        return timing


class LlamaSwapAdapter(OpenAICompatibleAdapter):
    adapter_type = "llama-swap"

    def capabilities(self):
        out = super().capabilities()
        out.update({
            "nativeTiming": True,
            "runtimeContextDiscovery": True,
            "perRequestContextControl": False,
            # llama-swap documents unload routes, but ordinary benchmarks do not
            # unload the production runtime unless a future manifest capability
            # explicitly opts into that disruptive action.
            "unload": False,
        })
        return out

    def get_runtime_context(self, model_id):
        """Read the routed llama.cpp server's actual context when `/props`
        exposes it; fall back to an explicit manifest value and otherwise leave
        it unknown.  Never infer context from the model name."""
        try:
            props = self._json(
                "/props?model=" + urllib.parse.quote(str(model_id), safe=""), timeout=15)
        except TargetError:
            return self.spec.runtime_context
        candidates = [
            props.get("n_ctx") if isinstance(props, dict) else None,
            ((props.get("default_generation_settings") or {}).get("n_ctx")
             if isinstance(props, dict) else None),
            ((props.get("generation_settings") or {}).get("n_ctx")
             if isinstance(props, dict) else None),
        ]
        for value in candidates:
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed
        return self.spec.runtime_context

    def list_models(self):
        models = super().list_models()
        try:
            running_payload = self._json("/running", timeout=4)
            running = running_payload.get("running") if isinstance(running_payload, dict) else []
            ids = set()
            for item in running or []:
                if isinstance(item, str):
                    ids.add(item)
                elif isinstance(item, dict):
                    candidate = item.get("id") or item.get("model") or item.get("name")
                    if candidate:
                        ids.add(candidate)
            for model in models:
                model["loaded"] = model["id"] in ids
        except TargetError:
            pass
        return models

    def probe(self):
        if not self.spec.enabled:
            return self.describe("DISABLED", "Target is disabled in the benchmark manifest.", [])
        try:
            with self._open("/health", timeout=4) as response:
                if response.read(64).decode("utf-8", "replace").strip().upper() != "OK":
                    raise TargetCompatibilityError("llama-swap /health did not return OK")
            models = self.list_models()
            if not models:
                return self.describe("INCOMPATIBLE", "llama-swap returned no models.", [])
            return self.describe("READY", f"llama-swap is ready with {len(models)} models.", models)
        except TargetCompatibilityError as exc:
            return self.describe("INCOMPATIBLE", str(exc), [])
        except TargetError as exc:
            return self.describe("UNAVAILABLE", str(exc), [])


def adapter_for(spec):
    cls = {
        "ollama": OllamaAdapter,
        "llama-swap": LlamaSwapAdapter,
        "openai-compatible": OpenAICompatibleAdapter,
    }.get(spec.type)
    if cls is None:
        raise TargetConfigError(f"unknown adapter type: {spec.type}")
    return cls(spec)


def _timeout_for_context(num_ctx):
    try:
        extra = (int(num_ctx) // 8192) * 30
    except (TypeError, ValueError):
        extra = 0
    return min(600, 300 + extra)
