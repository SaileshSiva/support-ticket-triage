#!/usr/bin/env bash
# Train a model and send it through the quality gate.
# Usage: scripts/test_gate.sh good|bad
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  good) options=() ;;
  bad) options=(--shuffle-labels) ;;
  *) echo "Usage: $0 good|bad"; exit 2 ;;
esac

out="build/gate-test/$1"
python src/prepare.py --output-dir "$out/data"
python src/train.py --train "$out/data/train.csv" --model-dir "$out/model" ${options[@]+"${options[@]}"}
python src/evaluate.py --test "$out/data/test.csv" --model-dir "$out/model" --output-dir "$out/evaluation"
python src/gate.py --metrics "$out/evaluation/metrics.json"
