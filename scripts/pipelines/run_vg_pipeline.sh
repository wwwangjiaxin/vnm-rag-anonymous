#!/usr/bin/env bash
set -euo pipefail
export DATASET="vg"
export SCRIPT_DIR="vg"
export LANGS=${LANGS:-"bn hi ma ha"}
export SPLIT=${SPLIT:-"test"}
bash scripts/pipelines/_run_dataset_pipeline.sh
