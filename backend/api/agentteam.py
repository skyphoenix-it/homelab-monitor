"""Safe loopback bridge from HomeLab Monitor to AgentTeam model control."""
import http.client
import json
import os
import re
from urllib.parse import quote, urlsplit

from flask import Blueprint, jsonify, request


bp = Blueprint("agentteam", __name__)

_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_REQUEST_BYTES = 2048
_PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$")
_ACTIONS = {"warm", "unload", "verify", "set_context", "remove_artifact"}
_TASK_TYPES = {
    "architecture", "coding", "testing", "security", "analysis", "review",
    "integration-fix", "conflict-resolution",
}


class AgentTeamBridgeError(RuntimeError):
    pass


def _target():
    raw = os.environ.get("AGENTTEAM_URL", "http://127.0.0.1:4310").strip()
    parsed = urlsplit(raw)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in ("", "/")):
        raise AgentTeamBridgeError("AgentTeam must use a credential-free loopback HTTP URL")
    try:
        port = parsed.port or 80
    except ValueError as exc:
        raise AgentTeamBridgeError("AgentTeam loopback URL has an invalid port") from exc
    return parsed.hostname, port


def _agentteam_request(method, path, payload=None, timeout=30):
    host, port = _target()
    body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except (OSError, TimeoutError, http.client.HTTPException) as exc:
        raise AgentTeamBridgeError("AgentTeam is unavailable on the configured loopback endpoint") from exc
    finally:
        connection.close()
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise AgentTeamBridgeError("AgentTeam response exceeded the safety limit")
    try:
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError) as exc:
        raise AgentTeamBridgeError("AgentTeam returned an invalid response") from exc
    if not isinstance(data, dict):
        raise AgentTeamBridgeError("AgentTeam returned an invalid response")
    return response.status, data


def _controls_enabled():
    import app as _app
    return bool(_app.ENABLE_CONTROLS)


def _json_body():
    if request.content_length and request.content_length > _MAX_REQUEST_BYTES:
        return None, (jsonify({"ok": False, "error": "request is too large"}), 413)
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return None, (jsonify({"ok": False, "error": "request body must be a JSON object"}), 400)
    return body, None


def _upstream_response(status, data):
    if status < 400:
        return jsonify(data), status
    message = data.get("message") or data.get("error") or "AgentTeam rejected the operation"
    return jsonify({"ok": False, "error": str(message)[:300]}), min(max(status, 400), 599)


@bp.get("/api/agentteam/models")
def api_agentteam_models():
    try:
        status, data = _agentteam_request("GET", "/api/models/control")
    except AgentTeamBridgeError as exc:
        return jsonify({"available": False, "controls_enabled": _controls_enabled(), "reason": str(exc)}), 200
    if status >= 400:
        return jsonify({"available": False, "controls_enabled": _controls_enabled(),
                        "reason": "AgentTeam model control is unavailable"}), 200
    data["available"] = True
    data["controls_enabled"] = _controls_enabled()
    return jsonify(data)


@bp.post("/api/agentteam/models/<profile_id>/actions")
def api_agentteam_model_action(profile_id):
    if not _controls_enabled():
        return jsonify({"ok": False, "error": "Model controls are disabled (ENABLE_CONTROLS=0)"}), 403
    if not _PROFILE_RE.fullmatch(profile_id or ""):
        return jsonify({"ok": False, "error": "invalid runtime profile ID"}), 400
    body, error = _json_body()
    if error:
        return error
    if set(body) - {"action", "context", "confirmation"}:
        return jsonify({"ok": False, "error": "unknown model action field"}), 400
    action = body.get("action")
    if action not in _ACTIONS:
        return jsonify({"ok": False, "error": "invalid model action"}), 400
    payload = {"action": action}
    if "context" in body:
        context = body["context"]
        if isinstance(context, bool) or not isinstance(context, int) or not 0 < context <= 1_048_576:
            return jsonify({"ok": False, "error": "context must be a positive integer"}), 400
        payload["context"] = context
    if "confirmation" in body:
        confirmation = body["confirmation"]
        if not isinstance(confirmation, str) or len(confirmation) > 512:
            return jsonify({"ok": False, "error": "confirmation must be a short string"}), 400
        payload["confirmation"] = confirmation
    try:
        status, data = _agentteam_request(
            "POST", "/api/models/%s/actions" % quote(profile_id, safe=""), payload, timeout=900)
    except AgentTeamBridgeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    return _upstream_response(status, data)


@bp.put("/api/agentteam/routes/<task_type>")
def api_agentteam_route(task_type):
    if not _controls_enabled():
        return jsonify({"ok": False, "error": "Model controls are disabled (ENABLE_CONTROLS=0)"}), 403
    if task_type not in _TASK_TYPES:
        return jsonify({"ok": False, "error": "invalid task type"}), 400
    body, error = _json_body()
    if error:
        return error
    if set(body) != {"profileId"} or not isinstance(body.get("profileId"), str):
        return jsonify({"ok": False, "error": "profileId is required"}), 400
    profile_id = body["profileId"]
    if not _PROFILE_RE.fullmatch(profile_id):
        return jsonify({"ok": False, "error": "invalid runtime profile ID"}), 400
    try:
        status, data = _agentteam_request(
            "PUT", "/api/models/routes/%s" % quote(task_type, safe=""), {"profileId": profile_id}, timeout=90)
    except AgentTeamBridgeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    return _upstream_response(status, data)
