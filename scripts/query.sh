#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"query text\" [top_k]"
  exit 1
fi

QUERY="$1"
TOP_K="${2:-3}"

curl -s -X POST http://localhost:8090/infer \
  -H 'Content-Type: application/json' \
  -d "{\"query\": \"${QUERY}\", \"top_k\": ${TOP_K}}" | cat
echo
