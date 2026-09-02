"""Safe loopback bridge from HomeLab Monitor to AgentTeam model control."""
import http.client
import json
import os
import re
from urllib.parse import quote, urlencode, urlsplit

from flask import Blueprint, jsonify, request


bp = Blueprint("agentteam", __name__)

_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_REQUEST_BYTES = 8192
_PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_ACTIONS = {"warm", "unload", "verify", "set_context", "remove_artifact"}
_OPERATION_STATES = {
    "QUEUED", "RUNNING", "COMPLETED", "BLOCKED", "CANCELLING", "CANCELLED", "FAILED",
}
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


def _read_response(path, query=None):
    suffix = "" if not query else "?" + urlencode(query)
    try:
        status, data = _agentteam_request("GET", path + suffix)
    except AgentTeamBridgeError as exc:
        return jsonify({"available": False, "controls_enabled": _controls_enabled(),
                        "reason": str(exc)}), 200
    if status >= 400:
        return jsonify({"available": False, "controls_enabled": _controls_enabled(),
                        "reason": "AgentTeam endpoint is unavailable"}), 200
    data["available"] = True
    data["controls_enabled"] = _controls_enabled()
    return jsonify(data)


def _strict_query(allowed):
    unknown = set(request.args) - set(allowed)
    if unknown:
        return None, (jsonify({"ok": False, "error": "unknown query field"}), 400)
    values = {}
    for key in request.args:
        entries = request.args.getlist(key)
        if len(entries) != 1:
            return None, (jsonify({"ok": False, "error": "query fields may appear only once"}), 400)
        values[key] = entries[0]
    return values, None


def _short_text(value, limit):
    return isinstance(value, str) and 0 < len(value) <= limit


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


@bp.get("/api/agentteam/recommendations")
def api_agentteam_recommendations():
    query, error = _strict_query({"suiteVersionId", "campaignId", "mode"})
    if error:
        return error
    for key in ("suiteVersionId", "campaignId"):
        if key in query and not _short_text(query[key], 256):
            return jsonify({"ok": False, "error": "%s must be a short identifier" % key}), 400
    if "mode" in query and query["mode"] not in {"controlled", "native"}:
        return jsonify({"ok": False, "error": "mode must be controlled or native"}), 400
    return _read_response("/api/benchmarks/recommendations", query)


@bp.get("/api/agentteam/campaigns/<campaign_id>")
def api_agentteam_campaign_evidence(campaign_id):
    if not _IDENTIFIER_RE.fullmatch(campaign_id or ""):
        return jsonify({"ok": False, "error": "invalid campaign ID"}), 400
    query, error = _strict_query(set())
    if error:
        return error
    return _read_response(
        "/api/benchmarks/campaigns/%s" % quote(campaign_id, safe=""), query)


@bp.get("/api/agentteam/trials/<trial_id>")
def api_agentteam_trial_evidence(trial_id):
    if not _IDENTIFIER_RE.fullmatch(trial_id or ""):
        return jsonify({"ok": False, "error": "invalid trial ID"}), 400
    query, error = _strict_query(set())
    if error:
        return error
    return _read_response(
        "/api/benchmarks/trials/%s" % quote(trial_id, safe=""), query)


@bp.get("/api/agentteam/operations")
def api_agentteam_operations():
    query, error = _strict_query({"state", "profileId", "limit"})
    if error:
        return error
    if "state" in query and query["state"] not in _OPERATION_STATES:
        return jsonify({"ok": False, "error": "invalid operation state"}), 400
    if "profileId" in query and not _PROFILE_RE.fullmatch(query["profileId"]):
        return jsonify({"ok": False, "error": "invalid runtime profile ID"}), 400
    if "limit" in query:
        try:
            limit = int(query["limit"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "limit must be an integer"}), 400
        if not 1 <= limit <= 200 or str(limit) != query["limit"]:
            return jsonify({"ok": False, "error": "limit must be between 1 and 200"}), 400
        query["limit"] = str(limit)
    return _read_response("/api/models/operations", query)


@bp.post("/api/agentteam/operations")
def api_agentteam_operation_create():
    if not _controls_enabled():
        return jsonify({"ok": False, "error": "Model controls are disabled (ENABLE_CONTROLS=0)"}), 403
    body, error = _json_body()
    if error:
        return error
    required = {"idempotencyKey", "runtimeProfileId", "action"}
    if not required.issubset(body) or set(body) - required - {"context", "confirmation"}:
        return jsonify({"ok": False, "error": "operation fields are invalid"}), 400
    if not _short_text(body.get("idempotencyKey"), 512):
        return jsonify({"ok": False, "error": "idempotencyKey is required"}), 400
    profile_id = body.get("runtimeProfileId")
    if not isinstance(profile_id, str) or not _PROFILE_RE.fullmatch(profile_id):
        return jsonify({"ok": False, "error": "invalid runtime profile ID"}), 400
    action = body.get("action")
    if action not in _ACTIONS:
        return jsonify({"ok": False, "error": "invalid model action"}), 400
    payload = {"idempotencyKey": body["idempotencyKey"],
               "runtimeProfileId": profile_id, "action": action}
    if "context" in body:
        context = body["context"]
        if (action != "set_context" or isinstance(context, bool)
                or not isinstance(context, int) or not 0 < context <= 1_048_576):
            return jsonify({"ok": False, "error": "context is valid only for set_context"}), 400
        payload["context"] = context
    if "confirmation" in body:
        confirmation = body["confirmation"]
        if action != "remove_artifact" or not isinstance(confirmation, str) or len(confirmation) > 512:
            return jsonify({"ok": False, "error": "confirmation is valid only for remove_artifact"}), 400
        payload["confirmation"] = confirmation
    try:
        status, data = _agentteam_request("POST", "/api/models/operations", payload, timeout=30)
    except AgentTeamBridgeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    return _upstream_response(status, data)


@bp.post("/api/agentteam/operations/<operation_id>/cancel")
def api_agentteam_operation_cancel(operation_id):
    if not _controls_enabled():
        return jsonify({"ok": False, "error": "Model controls are disabled (ENABLE_CONTROLS=0)"}), 403
    if not _IDENTIFIER_RE.fullmatch(operation_id or ""):
        return jsonify({"ok": False, "error": "invalid operation ID"}), 400
    body, error = _json_body()
    if error:
        return error
    if set(body) != {"reason"} or not _short_text(body.get("reason"), 4000):
        return jsonify({"ok": False, "error": "reason is required"}), 400
    try:
        status, data = _agentteam_request(
            "POST", "/api/models/operations/%s/cancel" % quote(operation_id, safe=""),
            {"reason": body["reason"]}, timeout=30)
    except AgentTeamBridgeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    return _upstream_response(status, data)


@bp.get("/api/agentteam/capacity")
def api_agentteam_capacity():
    query, error = _strict_query({"profileId", "context"})
    if error:
        return error
    profile_id = query.get("profileId")
    if profile_id is None or not _PROFILE_RE.fullmatch(profile_id):
        return jsonify({"ok": False, "error": "valid profileId is required"}), 400
    if "context" in query:
        try:
            context = int(query["context"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "context must be an integer"}), 400
        if not 0 < context <= 1_048_576 or str(context) != query["context"]:
            return jsonify({"ok": False, "error": "context must be a positive integer"}), 400
        query["context"] = str(context)
    return _read_response("/api/models/capacity", query)


@bp.get("/api/agentteam/maintenance/<group>")
def api_agentteam_maintenance(group):
    if not _IDENTIFIER_RE.fullmatch(group or ""):
        return jsonify({"ok": False, "error": "invalid runtime group"}), 400
    query, error = _strict_query(set())
    if error:
        return error
    return _read_response("/api/models/maintenance/%s" % quote(group, safe=""), query)


@bp.put("/api/agentteam/maintenance/<group>")
def api_agentteam_maintenance_update(group):
    if not _controls_enabled():
        return jsonify({"ok": False, "error": "Model controls are disabled (ENABLE_CONTROLS=0)"}), 403
    if not _IDENTIFIER_RE.fullmatch(group or ""):
        return jsonify({"ok": False, "error": "invalid runtime group"}), 400
    body, error = _json_body()
    if error:
        return error
    if (set(body) != {"locked", "reason"} or not isinstance(body.get("locked"), bool)
            or not _short_text(body.get("reason"), 4000)):
        return jsonify({"ok": False, "error": "locked and reason are required"}), 400
    try:
        status, data = _agentteam_request(
            "PUT", "/api/models/maintenance/%s" % quote(group, safe=""),
            {"locked": body["locked"], "reason": body["reason"]}, timeout=30)
    except AgentTeamBridgeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    return _upstream_response(status, data)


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
