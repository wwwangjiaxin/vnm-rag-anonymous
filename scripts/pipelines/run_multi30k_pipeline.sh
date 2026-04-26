#!/usr/bin/env bash
set -euo pipefail
export DATASET="multi30k"
export SCRIPT_DIR="multi30k"
export LANGS=${LANGS:-"de fr cs"}
export SPLIT=${SPLIT:-"test_2016_flickr"}
bash scripts/pipelines/_run_dataset_pipeline.sh
