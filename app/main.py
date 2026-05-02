from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.gemm_brain import GemmBrain, IntentRecord
from app.ha_compat import bind as _ha_compat_bind
from app.ha_compat import router as ha_compat_router
from app.rwif4_bridge import build_rwif4_intent_bank
from app.state_engine import StateEngine


class InferRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=25)
    allow_abstain: bool = True
    # Optional HA ConversationInput-compatible context fields (ignored by GEMM,
    # passed through in response for caller correlation).
    language: str | None = None
    satellite_id: str | None = None
    device_id: str | None = None
    # When True the response is wrapped in an IntentResponse-compatible envelope.
    ha_compat: bool = False


class LoadIntentFileRequest(BaseModel):
    path: str


class UpsertIntentRequest(BaseModel):
    id: str
    action: str
    utterances: list[str]
    slots: dict[str, str] = Field(default_factory=dict)
    source_token_id: int | None = None


class DeleteIntentRequest(BaseModel):
    id: str


class LoadRwif4Request(BaseModel):
    lattice_path: str
    mapping_path: str
    top_k: int = Field(default=1024, ge=16, le=8192)
    max_solids: int | None = Field(default=None, ge=1)


class UpsertEntityRequest(BaseModel):
    entity_id: str
    domain: str
    state: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class ExecuteActionRequest(BaseModel):
    action: str
    slots: dict[str, str] = Field(default_factory=dict)
    source: str = "api"


class RouteExecuteRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=25)
    allow_abstain: bool = True
    dry_run: bool = False
    # Optional HA ConversationInput-compatible context fields.
    language: str | None = None
    satellite_id: str | None = None
    device_id: str | None = None
    # When True the final response is wrapped in IntentResponse envelope.
    ha_compat: bool = False


APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTENT_PATH = Path(os.getenv("INTENT_PATH", str(APP_ROOT / "data" / "intents.json")))
DEFAULT_STATE_PATH = Path(os.getenv("STATE_PATH", str(APP_ROOT / "data" / "entities.yaml")))

brain = GemmBrain(
    feature_dim=int(os.getenv("FEATURE_DIM", "4096")),
    abstain_margin=float(os.getenv("ABSTAIN_MARGIN", "0.08")),
    abstain_score=float(os.getenv("ABSTAIN_SCORE", "0.25")),
)
state_engine = StateEngine()

app = FastAPI(title="HA-Brain", version="0.1.0")
app.include_router(ha_compat_router)


@app.on_event("startup")
def startup_load_default_data() -> None:
    if DEFAULT_INTENT_PATH.exists():
        brain.load_json(DEFAULT_INTENT_PATH)
    if DEFAULT_STATE_PATH.exists():
        state_engine.load_yaml(DEFAULT_STATE_PATH)
    _ha_compat_bind(brain, state_engine)


@app.get("/health")
def health() -> dict[str, Any]:
    shape = tuple(brain.bank.shape) if brain.bank is not None else (0, brain.feature_dim)
    return {
        "ok": True,
        "records": len(brain.records),
        "entities": len(state_engine.entities),
        "events": len(state_engine.events),
        "bank_shape": shape,
        "abstain_margin": brain.abstain_margin,
        "abstain_score": brain.abstain_score,
    }


@app.post("/infer")
def infer(req: InferRequest) -> dict[str, Any]:
    try:
        result = brain.infer(req.query, top_k=req.top_k, allow_abstain=req.allow_abstain)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not req.ha_compat:
        return result

    # Wrap in IntentResponse-compatible envelope when ha_compat=True.
    from app.ha_compat import _build_ha_response  # noqa: PLC0415
    winner = result.get("winner", {})
    intent_name = winner.get("id", "unknown")
    if result.get("result") == "MATCH":
        return _build_ha_response(
            intent_name,
            f"Matched: {intent_name} (score {winner.get('score', 0):.3f})",
            "action_done",
        )
    return _build_ha_response(
        intent_name or "unknown",
        result.get("reason", "No match found."),
        "error",
        error_code="no_valid_targets",
    )


@app.post("/admin/load-intents")
def load_intents(req: LoadIntentFileRequest) -> dict[str, Any]:
    path = Path(req.path).expanduser().resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"file not found: {path}")
    brain.load_json(path)
    return {"loaded": True, "records": len(brain.records), "path": str(path)}


@app.post("/admin/save-intents")
def save_intents(req: LoadIntentFileRequest) -> dict[str, Any]:
    path = Path(req.path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    brain.save_json(path)
    return {"saved": True, "records": len(brain.records), "path": str(path)}


@app.post("/admin/upsert")
def upsert_intent(req: UpsertIntentRequest) -> dict[str, Any]:
    record = IntentRecord(
        id=req.id,
        action=req.action,
        utterances=req.utterances,
        slots=req.slots,
        source_token_id=req.source_token_id,
    )
    existing = next((r for r in brain.records if r.id == req.id), None)
    if existing is None:
        brain.add_record(record)
        op = "insert"
    else:
        brain.update_record(
            req.id,
            action=req.action,
            utterances=req.utterances,
            slots=req.slots,
            source_token_id=req.source_token_id,
        )
        op = "update"
    return {"ok": True, "operation": op, "records": len(brain.records)}


@app.post("/admin/delete")
def delete_intent(req: DeleteIntentRequest) -> dict[str, Any]:
    try:
        brain.remove_record(req.id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "records": len(brain.records)}


@app.post("/admin/load-rwif4")
def load_rwif4(req: LoadRwif4Request) -> dict[str, Any]:
    try:
        records, matrix = build_rwif4_intent_bank(
            lattice_path=req.lattice_path,
            mapping_path=req.mapping_path,
            top_k=req.top_k,
            max_solids=req.max_solids,
        )
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=400, detail=f"rwif4 load failed: {exc}") from exc

    brain.replace_bank_from_matrix(records, matrix)
    return {
        "ok": True,
        "mode": "rwif4",
        "records": len(records),
        "bank_shape": tuple(matrix.shape),
    }


@app.get("/admin/records")
def records() -> list[dict[str, Any]]:
    return [r.__dict__ for r in brain.records]


@app.post("/admin/load-npy")
def load_npy(req: LoadIntentFileRequest) -> dict[str, Any]:
    npy_path = Path(req.path).expanduser().resolve()
    if not npy_path.exists():
        raise HTTPException(status_code=404, detail=f"file not found: {npy_path}")
    meta_path = npy_path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail=f"meta file not found: {meta_path}")

    matrix = np.load(npy_path)
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    records = [
        IntentRecord(
            id=f"rwif4.{int(item['solid_index'])}",
            action="rwif4.match",
            utterances=[f"source token {item.get('source_token_id')}"] if item.get("source_token_id") is not None else ["rwif4 solid"],
            slots={"solid_index": str(item["solid_index"])},
            source_token_id=item.get("source_token_id"),
        )
        for item in raw_meta
    ]
    brain.replace_bank_from_matrix(records, matrix)

    return {
        "ok": True,
        "mode": "npy",
        "records": len(records),
        "bank_shape": tuple(matrix.shape),
        "source": str(npy_path),
    }


@app.post("/state/load")
def load_state(req: LoadIntentFileRequest) -> dict[str, Any]:
    path = Path(req.path).expanduser().resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"file not found: {path}")
    state_engine.load_yaml(path)
    return {"loaded": True, "entities": len(state_engine.entities), "path": str(path)}


@app.post("/state/save")
def save_state(req: LoadIntentFileRequest) -> dict[str, Any]:
    path = Path(req.path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    state_engine.save_yaml(path)
    return {"saved": True, "entities": len(state_engine.entities), "path": str(path)}


@app.get("/state/entities")
def list_entities() -> list[dict[str, Any]]:
    return [item.__dict__ for item in state_engine.list_entities()]


@app.post("/state/upsert")
def upsert_entity(req: UpsertEntityRequest) -> dict[str, Any]:
    entity = state_engine.upsert_entity(
        entity_id=req.entity_id,
        domain=req.domain,
        state=req.state,
        attributes=req.attributes,
    )
    return {"ok": True, "entity": entity.__dict__}


@app.post("/engine/execute-action")
def execute_action(req: ExecuteActionRequest) -> dict[str, Any]:
    try:
        return state_engine.apply_action(req.action, req.slots, source=req.source)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/engine/route-execute")
def route_execute(req: RouteExecuteRequest) -> dict[str, Any]:
    try:
        route = brain.infer(req.query, top_k=req.top_k, allow_abstain=req.allow_abstain)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if route.get("result") != "MATCH":
        return {"ok": True, "executed": False, "route": route}

    winner = route.get("winner", {})
    if req.dry_run:
        return {"ok": True, "executed": False, "dry_run": True, "route": route}

    try:
        execution = state_engine.apply_action(
            action=str(winner.get("action", "")),
            slots=dict(winner.get("slots", {})),
            source="route-execute",
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=f"execution failed: {exc}") from exc

    return {
        "ok": True,
        "executed": True,
        "route": route,
        "execution": execution,
    }
