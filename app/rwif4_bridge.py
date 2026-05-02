from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from app.gemm_brain import IntentRecord, l2_normalize

try:
    from prototypes.gwq.rwif4 import Rwif4Lattice, read_pattern_from_neuron
except ModuleNotFoundError:
    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.append(str(workspace_root))
    from prototypes.gwq.rwif4 import Rwif4Lattice, read_pattern_from_neuron


def _token_id_from_solid(lattice: Rwif4Lattice, idx: int) -> int | None:
    solid = lattice.solid(idx)
    header = solid.payload.get("_rwif4_header", {}) if hasattr(solid, "payload") else {}
    token_id = header.get("source_token_id")
    return int(token_id) if token_id is not None else None


def build_rwif4_intent_bank(
    lattice_path: str,
    mapping_path: str,
    top_k: int = 1024,
    max_solids: int | None = None,
) -> tuple[list[IntentRecord], np.ndarray]:
    """
    Build a dense GEMM matrix from RWIF4 solids using OLLC coefficient maps.

    mapping_path JSON schema:
      [
        {
          "id": "intent.light_on_kitchen",
          "action": "light.turn_on",
          "utterances": ["turn on kitchen lights"],
          "slots": {"area": "kitchen"},
          "source_token_id": 123
        }
      ]
    """
    lattice = Rwif4Lattice(lattice_path)
    vocab = lattice.top_k_vocabulary(top_k)
    vocab_index = {pair: i for i, pair in enumerate(vocab)}

    mapping_items = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    by_token = {int(item["source_token_id"]): item for item in mapping_items}

    total = len(lattice) if max_solids is None else min(int(max_solids), len(lattice))
    rows: list[np.ndarray] = []
    records: list[IntentRecord] = []

    for i in range(total):
        token_id = _token_id_from_solid(lattice, i)
        if token_id is None or token_id not in by_token:
            continue

        coeff_map = read_pattern_from_neuron(lattice.solid(i))
        row = np.zeros((len(vocab),), dtype=np.float32)
        for addr, value in coeff_map.items():
            pos = vocab_index.get((int(addr[0]), int(addr[1])))
            if pos is not None:
                row[pos] = float(abs(value))

        if not np.any(row):
            continue

        item = by_token[token_id]
        records.append(
            IntentRecord(
                id=str(item["id"]),
                action=str(item["action"]),
                utterances=list(item.get("utterances", [])),
                slots=dict(item.get("slots", {})),
                source_token_id=token_id,
            )
        )
        rows.append(row)

    if not rows:
        raise RuntimeError("no mapped rows were built from RWIF4 lattice")

    matrix = l2_normalize(np.stack(rows, axis=0), axis=1)
    return records, matrix


def export_rwif4_bank(
    lattice_path: str,
    out_bank_path: str,
    out_meta_path: str,
    top_k: int = 1024,
    max_solids: int | None = None,
) -> dict[str, int]:
    """
    Export a standalone RWIF4-derived matrix artifact for offline GEMM usage.
    """
    lattice = Rwif4Lattice(lattice_path)
    vocab = lattice.top_k_vocabulary(top_k)
    vocab_index = {pair: i for i, pair in enumerate(vocab)}

    total = len(lattice) if max_solids is None else min(int(max_solids), len(lattice))
    rows: list[np.ndarray] = []
    meta: list[dict[str, int | None]] = []

    for i in range(total):
        coeff_map = read_pattern_from_neuron(lattice.solid(i))
        row = np.zeros((len(vocab),), dtype=np.float32)
        for addr, value in coeff_map.items():
            pos = vocab_index.get((int(addr[0]), int(addr[1])))
            if pos is not None:
                row[pos] = float(abs(value))
        if np.any(row):
            rows.append(row)
            meta.append({"solid_index": i, "source_token_id": _token_id_from_solid(lattice, i)})

    if not rows:
        raise RuntimeError("no rows could be exported from RWIF4 lattice")

    matrix = l2_normalize(np.stack(rows, axis=0), axis=1).astype(np.float16)
    np.save(out_bank_path, matrix)
    Path(out_meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "rows": int(matrix.shape[0]),
        "cols": int(matrix.shape[1]),
        "meta_rows": len(meta),
    }
