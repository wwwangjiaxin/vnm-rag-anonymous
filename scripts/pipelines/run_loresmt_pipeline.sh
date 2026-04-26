#!/usr/bin/env bash
set -euo pipefail
export DATASET="loresmt"
export SCRIPT_DIR="loresmt"
export LANGS=${LANGS:-"ha kr ti"}
export SPLIT=${SPLIT:-"test"}
bash scripts/pipelines/_run_dataset_pipeline.sh
