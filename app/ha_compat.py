from __future__ import annotations

"""HA-Compatible API layer.

Implements endpoints that mirror Home Assistant's REST API surface so that
existing HA automations, scripts, and `rest_command` configurations can talk
to HA-Brain with zero modification on the HA side.

Endpoints:
  POST /api/intent/handle           — direct intent dispatch (HA-format)
  POST /api/services/{domain}/{service}  — service call (HA-format)

Response schemas match homeassistant.helpers.intent.IntentResponse JSON
serialisation as observed in:
  homeassistant/components/intent/__init__.py  (IntentHandleView)
  homeassistant/helpers/intent.py              (IntentResponse)

HA slot convention (from source):
  Slots are stored as  {slot_name: {"value": ..., "text": ...}}
  The /api/intent/handle view accepts a flat "data" dict and wraps each value
  internally:  slots = {k: {"value": v} for k, v in data.items()}

  We follow the same convention: our flat internal slots are surfaced here as
  HA-style nested slots in the response.
"""

from typing import Any

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, Field

# Singletons are injected at startup from main.py to avoid circular imports.
_brain = None
_state_engine = None


def bind(brain: Any, state_engine: Any) -> None:
    """Inject GemmBrain + StateEngine singletons."""
    global _brain, _state_engine  # noqa: PLW0603
    _brain = brain
    _state_engine = state_engine


router = APIRouter(prefix="/api", tags=["ha-compat"])


# ── HA Vocabulary ──────────────────────────────────────────────────────────────

# Maps HA canonical PascalCase intent names to the action-op suffix used in
# our intent records.  Derived from:
#   homeassistant/components/intent/__init__.py  (OnOffIntentHandler etc.)
_HA_INTENT_TO_OP: dict[str, str] = {
    "HassTurnOn": "turn_on",
    "HassTurnOff": "turn_off",
    "HassToggle": "toggle",
    "HassGetState": "get_state",
    "HassGetTemperature": "read",
    "HassNevermind": "nevermind",
}

# Maps action-op → HA response_type string (from IntentResponseType enum).
_OP_TO_RESPONSE_TYPE: dict[str, str] = {
    "turn_on": "action_done",
    "turn_off": "action_done",
    "toggle": "action_done",
    "lock": "action_done",
    "unlock": "action_done",
    "get_state": "query_answer",
    "read": "query_answer",
    "nevermind": "action_done",
}

# Ops that are non-mutating reads (skip apply_action, query state engine).
_QUERY_OPS: frozenset[str] = frozenset({"get_state", "read"})


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_ha_response(
    intent_name: str,
    speech: str,
    response_type: str,
    success_targets: list[dict[str, Any]] | None = None,
    error_code: str | None = None,
) -> dict[str, Any]:
    """Return an IntentResponse-compatible dict matching HA's JSON shape."""
    resp: dict[str, Any] = {
        "intent": {"name": intent_name},
        "response_type": response_type,
        "speech": {"plain": {"speech": speech, "extra_data": None}},
        "data": {
            "success": success_targets or [],
            "failed": [],
            "targets": [],
        },
    }
    if error_code:
        resp["error_code"] = error_code
    return resp


def _ha_target(entity_id: str, friendly_name: str | None = None) -> dict[str, Any]:
    """Build an IntentResponseTarget dict."""
    return {
        "type": "entity",
        "id": entity_id,
        "name": friendly_name or entity_id,
    }


def _flat_slots_from_data(data: dict[str, Any]) -> dict[str, str]:
    """Convert HA 'data' (flat key→value) → our flat slot dict."""
    return {k: str(v) for k, v in data.items()}


def _nested_slots_from_flat(flat: dict[str, str]) -> dict[str, dict[str, str]]:
    """Convert our flat slot dict → HA nested  {name: {value, text}}  form."""
    return {k: {"value": v, "text": v} for k, v in flat.items()}


def _resolve_record(intent_name: str, slots: dict[str, str]) -> Any | None:
    """
    Find the best IntentRecord for a given HA intent name + slot context.

    Resolution order:
    1. Exact `record.id == intent_name`
    2. Records whose action-op tail matches the HA intent's mapped op,
       further narrowed by area/name slots.
    3. Fall back: GEMM inference on joined slot values as a text query.
    Returns None if nothing resolves.
    """
    if _brain is None:
        return None

    # 1. Exact id match.
    record = next((r for r in _brain.records if r.id == intent_name), None)
    if record is not None:
        return record

    # 2. Op-based narrowing.
    op = _HA_INTENT_TO_OP.get(intent_name, "")
    if op:
        candidates = [r for r in _brain.records if r.action.split(".")[-1] == op]
        area = slots.get("area", "").lower()
        name = slots.get("name", "").lower()
        domain = slots.get("domain", "").lower()
        if domain:
            candidates = [r for r in candidates if r.slots.get("domain", "").lower() == domain] or candidates
        if area:
            candidates = [r for r in candidates if r.slots.get("area", "").lower() == area] or candidates
        if name:
            candidates = [r for r in candidates if name in r.slots.get("name", "").lower()] or candidates
        if candidates:
            return candidates[0]

    return None


# ── Request models ─────────────────────────────────────────────────────────────

class IntentHandleRequest(BaseModel):
    """Mirrors HA's IntentHandleView POST body."""

    name: str
    data: dict[str, Any] = Field(default_factory=dict)
    language: str = "en"
    assistant: str | None = None
    device_id: str | None = None
    satellite_id: str | None = None


class ServiceCallRequest(BaseModel):
    """Mirrors HA's REST service call body (entity_id + optional extras)."""

    entity_id: str | None = None
    model_config = {"extra": "allow"}


# ── Routes ─────────────────────────────────────────────────────────────────────

@router.post("/intent/handle")
def ha_intent_handle(req: IntentHandleRequest) -> dict[str, Any]:
    """
    HA-compatible direct intent dispatch.

    Accepts the same JSON body as ``POST /api/intent/handle`` on a real HA
    instance.  Uses GEMM-Brain to resolve the intent → entity mapping, then
    executes the action via the state engine.

    Returns an IntentResponse-shaped dict (speech, response_type, data).
    """
    if _brain is None or _state_engine is None:
        raise HTTPException(status_code=503, detail="HA-Brain not initialized")

    slots = _flat_slots_from_data(req.data)
    intent_name = req.name

    record = _resolve_record(intent_name, slots)

    # Last-resort: GEMM on joined slot values or the intent name itself.
    if record is None:
        text_query = " ".join(str(v) for v in req.data.values()) if req.data else intent_name.lower().replace("hass", "")
        try:
            route = _brain.infer(text_query, top_k=3, allow_abstain=True)
        except RuntimeError:
            route = {"result": "ABSTAIN"}

        if route.get("result") != "MATCH":
            return _build_ha_response(
                intent_name,
                f"I couldn't resolve a target for '{intent_name}'.",
                "error",
                error_code="no_valid_targets",
            )

        winner = route["winner"]
        record = next((r for r in _brain.records if r.id == winner["id"]), None)
        if record is None:
            return _build_ha_response(
                intent_name, "No matching entity found.", "error", error_code="no_valid_targets"
            )
        # Merge GEMM-resolved slots under the caller's overrides.
        slots = {**dict(record.slots), **slots}

    # Merge record's default slots with caller's overrides.
    merged: dict[str, str] = {**dict(record.slots), **slots}
    action = record.action
    action_op = action.split(".")[-1]

    if action_op in _QUERY_OPS:
        # Read/query path — look up entity state without mutating.
        entity_id = merged.get("entity_id", "")
        try:
            entity = _state_engine.get_entity(entity_id)
        except KeyError as exc:
            return _build_ha_response(intent_name, str(exc), "error", error_code="no_valid_targets")

        friendly_name = entity.attributes.get("friendly_name", entity_id)
        return _build_ha_response(
            intent_name,
            f"{friendly_name} is {entity.state}.",
            "query_answer",
            success_targets=[_ha_target(entity_id, friendly_name)],
        )

    # Mutation path.
    entity_id = merged.get("entity_id", "")
    if not entity_id:
        return _build_ha_response(
            intent_name,
            "Could not resolve target entity — no entity_id in slots.",
            "error",
            error_code="no_valid_targets",
        )

    try:
        result = _state_engine.apply_action(action, merged, source="ha-compat")
    except (ValueError, KeyError) as exc:
        return _build_ha_response(
            intent_name, str(exc), "error", error_code="failed_to_handle"
        )

    entity = _state_engine.entities.get(entity_id)
    friendly_name = entity.attributes.get("friendly_name", entity_id) if entity else entity_id
    new_state = result.get("entity", {}).get("state", "")
    response_type = _OP_TO_RESPONSE_TYPE.get(action_op, "action_done")

    return _build_ha_response(
        intent_name,
        f"{friendly_name} is now {new_state}." if new_state else "Done.",
        response_type,
        success_targets=[_ha_target(entity_id, friendly_name)],
    )


@router.post("/services/{domain}/{service}")
def ha_service_call(
    domain: str = Path(..., description="HA domain, e.g. 'light'"),
    service: str = Path(..., description="HA service, e.g. 'turn_on'"),
    body: ServiceCallRequest | None = None,
) -> dict[str, Any]:
    """
    HA-compatible service call endpoint.

    Mirrors ``POST /api/services/{domain}/{service}`` on a real HA instance.
    Routes directly to the state engine without GEMM inference.

    Body: ``{"entity_id": "light.kitchen"}``
    Returns: ``{"result": "ok", "entity": {...}}``
    """
    if _state_engine is None:
        raise HTTPException(status_code=503, detail="State engine not initialized")

    entity_id = body.entity_id if body and body.entity_id else None
    if not entity_id:
        raise HTTPException(status_code=400, detail="entity_id is required in request body")

    action = f"{domain}.{service}"
    try:
        result = _state_engine.apply_action(action, {"entity_id": entity_id}, source="ha-service-call")
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"result": "ok", "entity": result.get("entity", {})}
