# HA-Brain

Deterministic Home Assistant intent router powered by a GEMM compute path.

This project is designed as a standalone GitHub-ready repository under `HA-Brain/`.
It supports two operating modes:

1. JSON intent bank mode (default): programmable intent/action records.
2. RWIF4 + OLLC mode: build rows from RWIF4 solids and map `source_token_id` to HA actions.

## Why this architecture

- Deterministic routing: `argmax(normalize(query) @ bank.T)`.
- Fast updates: edit JSON, rebuild bank, no model retraining.
- Portable runtime: CPU-only Docker container.
- Safe fallback: ABSTAIN on low-confidence matches.

## Project layout

- `app/main.py`: FastAPI service.
- `app/gemm_brain.py`: core GEMM inference engine.
- `app/rwif4_bridge.py`: RWIF4/OLLC ingestion bridge.
- `data/intents.json`: starter HA-style intent dataset.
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
2. HA posts utterance to `/infer`.
3. HA executes returned `winner.action` with `winner.slots`.
4. If `result == "ABSTAIN"`, HA falls back to default NLU or asks for clarification.

## Notes

- This is an intent-routing brain, not a full replacement for HA integration runtime.
- Keep Home Assistant as the execution plane; use HA-Brain as deterministic decision plane.
- Default thresholds: `abstain_score = 0.25`, `abstain_margin = 0.08`.
