from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.gemm_brain import GemmBrain, IntentRecord
from app.rwif4_bridge import build_rwif4_intent_bank


class InferRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=25)
    allow_abstain: bool = True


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


APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTENT_PATH = Path(os.getenv("INTENT_PATH", str(APP_ROOT / "data" / "intents.json")))

brain = GemmBrain(
    feature_dim=int(os.getenv("FEATURE_DIM", "4096")),
    abstain_margin=float(os.getenv("ABSTAIN_MARGIN", "0.08")),
    abstain_score=float(os.getenv("ABSTAIN_SCORE", "0.25")),
)

app = FastAPI(title="HA-Brain", version="0.1.0")


@app.on_event("startup")
def startup_load_default_data() -> None:
    if DEFAULT_INTENT_PATH.exists():
        brain.load_json(DEFAULT_INTENT_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    shape = tuple(brain.bank.shape) if brain.bank is not None else (0, brain.feature_dim)
    return {
        "ok": True,
        "records": len(brain.records),
        "bank_shape": shape,
        "abstain_margin": brain.abstain_margin,
        "abstain_score": brain.abstain_score,
    }


@app.post("/infer")
def infer(req: InferRequest) -> dict[str, Any]:
    try:
        return brain.infer(req.query, top_k=req.top_k, allow_abstain=req.allow_abstain)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
