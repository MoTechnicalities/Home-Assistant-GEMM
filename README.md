# HA-Brain

Deterministic Home Assistant intent router powered by a GEMM compute path.

This project is designed as a standalone GitHub-ready repository under `HA-Brain/`.
It supports two operating modes:

1. JSON intent bank mode (default): programmable intent/action records.
2. RWIF4 + OLLC mode: build rows from RWIF4 solids and map `source_token_id` to HA actions.

Stage 2 adds an internal execution engine with config-file-driven entity state.

## Why this architecture

- Deterministic routing: `argmax(normalize(query) @ bank.T)`.
- Fast updates: edit JSON, rebuild bank, no model retraining.
- Portable runtime: CPU-only Docker container.
- Safe fallback: ABSTAIN on low-confidence matches.
- Config-first state engine: entity model loads/saves YAML.

## Project layout

- `app/main.py`: FastAPI service.
- `app/gemm_brain.py`: core GEMM inference engine.
- `app/rwif4_bridge.py`: RWIF4/OLLC ingestion bridge.
- `app/state_engine.py`: deterministic entity state and action execution engine.
- `data/intents.json`: starter HA-style intent dataset.
- `data/entities.yaml`: starter entity state config.
- `data/rwif4_intent_mapping.example.json`: RWIF4 token mapping template.
- `scripts/export_rwif4_bank.py`: export float16 bank from RWIF4LAT.
- `docker-compose.yml`: local deployment stack.

## Quick start (Docker Compose)

```bash
cd HA-Brain
docker compose up --build
```

Service URL: `http://localhost:8090`

Health check:

```bash
curl http://localhost:8090/health
```

Inference:

```bash
curl -X POST http://localhost:8090/infer \
  -H 'Content-Type: application/json' \
  -d '{"query": "turn on kitchen lights", "top_k": 3}'
```

Exact-ID deterministic fast path:

```bash
curl -X POST http://localhost:8090/infer \
  -H 'Content-Type: application/json' \
  -d '{"query": "id:intent.lock_front_door"}'
```

## Admin API

- `POST /admin/load-intents`:

```json
{"path": "/app/data/intents.json"}
```

- `POST /admin/save-intents`:

```json
{"path": "/app/data/intents.json"}
```

- `POST /admin/upsert`:

```json
{
  "id": "intent.fan_on_office",
  "action": "fan.turn_on",
  "utterances": ["turn on office fan", "office fan on"],
  "slots": {"area": "office"}
}
```

- `POST /admin/delete`:

```json
{"id": "intent.fan_on_office"}
```

## Stage 2 engine API

- `POST /state/load`

```json
{"path": "/app/data/entities.yaml"}
```

- `POST /state/save`

```json
{"path": "/app/data/entities.yaml"}
```

- `GET /state/entities`

- `POST /state/upsert`

```json
{
  "entity_id": "switch.desk_lamp",
  "domain": "switch",
  "state": "off",
  "attributes": {"area": "office"}
}
```

- `POST /engine/execute-action`

```json
{
  "action": "light.turn_on",
  "slots": {"entity_id": "light.kitchen"},
  "source": "api"
}
```

- `POST /engine/route-execute` (intent route + execution)

```json
{
  "query": "turn on kitchen lights",
  "top_k": 3,
  "allow_abstain": true,
  "dry_run": false
}
```

This endpoint runs `/infer`, then executes `winner.action` + `winner.slots`
against the Stage 2 state engine unless the result is `ABSTAIN`.

## RWIF4 + OLLC mode

The bridge imports from the parent workspace implementation:

- `prototypes/gwq/rwif4.py`
- `prototypes/gwq/ollc.py` via `read_pattern_from_neuron`

### Load RWIF4 mapped intents directly into service

```bash
curl -X POST http://localhost:8090/admin/load-rwif4 \
  -H 'Content-Type: application/json' \
  -d '{
    "lattice_path": "/app/prototypes/gwq/akasha_layer0_topk1024_complex64.rwif4",
    "mapping_path": "/app/data/rwif4_intent_mapping.example.json",
    "top_k": 1024
  }'
```

### Export RWIF4 standalone bank artifact

From workspace root:

```bash
PYTHONPATH=. python HA-Brain/scripts/export_rwif4_bank.py \
  --lattice prototypes/gwq/akasha_layer0_topk1024_complex64.rwif4 \
  --out-bank HA-Brain/data/layer0_bank_f16.npy \
  --out-meta HA-Brain/data/layer0_bank_f16.meta.json \
  --top-k 1024
```

Then load into running service:

```bash
curl -X POST http://localhost:8090/admin/load-npy \
  -H 'Content-Type: application/json' \
  -d '{"path": "/app/data/layer0_bank_f16.npy"}'
```

## Home Assistant integration pattern

1. User utterance enters HA automation/voice pipeline.
2. HA posts utterance to `/engine/route-execute` (or `/infer` + `/engine/execute-action`).
3. HA-Brain routes intent and mutates entity state deterministically.
4. If `result == "ABSTAIN"`, HA falls back to default NLU or asks for clarification.

## Research hypothesis and proof of concept

HA-Brain is a practical proof-of-concept for a larger inference hypothesis:

- A deterministic matrix path can route intents reliably in bounded domains.
- Confidence gating (`abstain_score` + `abstain_margin`) improves safety over forced best-match behavior.
- Structured feature banks can be loaded from either editable JSON examples or RWIF4-derived artifacts.
- Separating routing from execution allows transparent, testable behavior while preserving HA's YAML/config workflow.

In short, this repo demonstrates that non-generative, GEMM-based routing can be a useful building block for real-world AI inference systems where reproducibility, speed, and controllability matter.

## Why this matters to the HA community

- Large community exposure improves reproducibility and independent validation.
- Deterministic routing makes automation behavior easier to debug and audit.
- YAML/config-first workflows remain intact, so adoption does not require replacing established HA practices.
- The architecture can coexist with existing HA assistants and fallback paths.

## Notes

- This is an intent-routing brain, not a full replacement for HA integration runtime.
- Keep Home Assistant as the UX/config plane; use HA-Brain as deterministic routing+engine plane.
- Default thresholds: `abstain_score = 0.25`, `abstain_margin = 0.08`.
