#!/usr/bin/env bash
# bash run_all.sh configs/smoke.json
set -euo pipefail
CONFIG="${1:-configs/smoke.json}"
python src/run_eval.py --config "$CONFIG" --task both
python src/summarise.py
