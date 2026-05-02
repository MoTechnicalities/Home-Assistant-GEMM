from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


EPS = 1e-12


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def char_ngrams(text: str, n: int = 3) -> list[str]:
    padded = f"  {normalize_text(text)}  "
    if len(padded) < n:
        return [padded]
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def stable_hash(token: str) -> int:
    # FNV-1a 32-bit for deterministic cross-run hashing.
    h = 2166136261
    for b in token.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    denom = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(denom, EPS)


@dataclass
class IntentRecord:
    id: str
    action: str
    utterances: list[str]
    slots: dict[str, str] = field(default_factory=dict)
    source_token_id: int | None = None


class GemmBrain:
    def __init__(
        self,
        feature_dim: int = 4096,
        abstain_margin: float = 0.08,
        abstain_score: float = 0.25,
    ) -> None:
        self.feature_dim = int(feature_dim)
        self.abstain_margin = float(abstain_margin)
        self.abstain_score = float(abstain_score)
        self.records: list[IntentRecord] = []
        self.bank: np.ndarray | None = None

    def set_records(self, records: list[IntentRecord]) -> None:
        self.records = list(records)
        self.rebuild_bank()

    def add_record(self, record: IntentRecord) -> None:
        if any(r.id == record.id for r in self.records):
            raise ValueError(f"record id already exists: {record.id}")
        self.records.append(record)
        self.rebuild_bank()

    def update_record(self, record_id: str, **changes: Any) -> None:
        target = next((r for r in self.records if r.id == record_id), None)
        if target is None:
            raise KeyError(f"record id not found: {record_id}")
        for key, value in changes.items():
            if not hasattr(target, key):
                raise KeyError(f"unknown field: {key}")
            setattr(target, key, value)
        self.rebuild_bank()

    def remove_record(self, record_id: str) -> None:
        before = len(self.records)
        self.records = [r for r in self.records if r.id != record_id]
        if len(self.records) == before:
            raise KeyError(f"record id not found: {record_id}")
        self.rebuild_bank()

    def _vectorize_text(self, text: str) -> np.ndarray:
        v = np.zeros((self.feature_dim,), dtype=np.float32)
        for token in char_ngrams(text, n=3):
            idx = stable_hash(token) % self.feature_dim
            v[idx] += 1.0
        return v

    def _record_vector(self, rec: IntentRecord) -> np.ndarray:
        texts = [f"id={rec.id}", f"action={rec.action}"] + rec.utterances
        merged = np.zeros((self.feature_dim,), dtype=np.float32)
        for text in texts:
            merged += self._vectorize_text(text)
        return merged

    def rebuild_bank(self) -> None:
        if not self.records:
            self.bank = np.zeros((0, self.feature_dim), dtype=np.float32)
            return
        rows = [self._record_vector(rec) for rec in self.records]
        matrix = np.stack(rows, axis=0)
        self.bank = l2_normalize(matrix, axis=1)

    def replace_bank_from_matrix(self, records: list[IntentRecord], matrix: np.ndarray) -> None:
        if matrix.ndim != 2:
            raise ValueError("matrix must be rank-2")
        if matrix.shape[0] != len(records):
            raise ValueError("matrix row count must match records")
        self.records = records
        self.bank = l2_normalize(matrix.astype(np.float32), axis=1)

    def _exact_id_match(self, query: str) -> dict[str, Any] | None:
        q = query.strip()
        if not q.startswith("id:"):
            return None
        wanted = q[3:].strip()
        rec = next((r for r in self.records if r.id == wanted), None)
        if rec is None:
            return {
                "query": query,
                "result": "ABSTAIN",
                "reason": "unknown_id",
            }
        return {
            "query": query,
            "result": "MATCH",
            "route": "exact-id",
            "winner": asdict(rec),
            "margin": 1.0,
            "top_k": [{**asdict(rec), "score": 1.0}],
        }

    def infer(self, query: str, top_k: int = 3, allow_abstain: bool = True) -> dict[str, Any]:
        if self.bank is None:
            self.rebuild_bank()
        if self.bank is None or self.bank.shape[0] == 0:
            raise RuntimeError("bank is empty")

        exact = self._exact_id_match(query)
        if exact is not None:
            return exact

        q = l2_normalize(self._vectorize_text(query)[None, :], axis=1)
        scores = (q @ self.bank.T)[0]
        k = min(int(top_k), len(self.records))
        top_idx = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_idx:
            rec = self.records[int(idx)]
            item = asdict(rec)
            item["score"] = float(scores[int(idx)])
            results.append(item)

        best = results[0]
        second = results[1] if len(results) > 1 else None
        margin = float(best["score"] - second["score"]) if second else float(best["score"])

        if allow_abstain and (best["score"] < self.abstain_score or margin < self.abstain_margin):
            return {
                "query": query,
                "result": "ABSTAIN",
                "reason": "low_confidence",
                "best_score": float(best["score"]),
                "margin": margin,
                "thresholds": {
                    "abstain_score": self.abstain_score,
                    "abstain_margin": self.abstain_margin,
                },
                "top_k": results,
            }

        return {
            "query": query,
            "result": "MATCH",
            "route": "gemm",
            "winner": best,
            "second_best": second,
            "margin": margin,
            "top_k": results,
        }

    def load_json(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.records = [IntentRecord(**item) for item in data]
        self.rebuild_bank()

    def save_json(self, path: str | Path) -> None:
        payload = [asdict(r) for r in self.records]
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
