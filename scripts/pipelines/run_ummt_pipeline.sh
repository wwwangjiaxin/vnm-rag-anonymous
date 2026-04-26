#!/usr/bin/env bash
set -euo pipefail
export DATASET="ummt"
export SCRIPT_DIR="ummt"
export LANGS=${LANGS:-"uy"}
export SPLIT=${SPLIT:-"test"}
bash scripts/pipelines/_run_dataset_pipeline.sh
