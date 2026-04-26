#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<EOF
Unified entry point for the VNM-RAG main pipeline.

Usage:
  bash run.sh --dataset <DATASET> --langs "<LANG_LIST>" [options]

Required:
  --dataset        vg | loresmt | ummt | multi30k
  --langs          space-separated language list, e.g. "bn hi ma ha"

Optional:
  --split          dataset split name
  --data-root      path to dataset root
  --clip-path      path to CLIP-ViT-H/14 checkpoint
  --vlm-path       path to Qwen3-VL-8B checkpoint
  --llm-path       path to Qwen3-32B checkpoint
  --qe-ckpt        path to COMET-QE checkpoint
  --topk           neighbor size k (default: 4)
  --alpha          fusion weight (default: 0.90)
  --prior-k        neighbors used for prior construction (default: 4)
EOF
}

DATASET=""; LANGS=""; SPLIT=""; DATA_ROOT=""; CLIP_PATH=""; VLM_PATH=""; LLM_PATH=""; QE_CKPT=""
TOPK="4"; ALPHA="0.90"; PRIOR_K="4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --langs) LANGS="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --clip-path) CLIP_PATH="$2"; shift 2 ;;
    --vlm-path) VLM_PATH="$2"; shift 2 ;;
    --llm-path) LLM_PATH="$2"; shift 2 ;;
    --qe-ckpt) QE_CKPT="$2"; shift 2 ;;
    --topk) TOPK="$2"; shift 2 ;;
    --alpha) ALPHA="$2"; shift 2 ;;
    --prior-k) PRIOR_K="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$DATASET" || -z "$LANGS" ]]; then
  echo "[ERROR] --dataset and --langs are required."
  usage
  exit 1
fi

export DATA_ROOT="${DATA_ROOT:-/path/to/data_root}"
export CLIP_PATH="${CLIP_PATH:-/path/to/CLIP-ViT-H-14}"
export QWEN3VL_PATH="${VLM_PATH:-/path/to/Qwen3-VL-8B}"
export VLM_PATH="$QWEN3VL_PATH"
export QWEN32B_PATH="${LLM_PATH:-/path/to/Qwen3-32B}"
export LLM_PATH="$QWEN32B_PATH"
export QE_CKPT="${QE_CKPT:-}"
export LANGS TOPK ALPHA PRIOR_K

case "$DATASET" in
  vg)
    export SPLIT="${SPLIT:-test}"
    bash scripts/pipelines/run_vg_pipeline.sh ;;
  loresmt)
    export SPLIT="${SPLIT:-test}"
    bash scripts/pipelines/run_loresmt_pipeline.sh ;;
  ummt)
    export SPLIT="${SPLIT:-test}"
    bash scripts/pipelines/run_ummt_pipeline.sh ;;
  multi30k)
    export SPLIT="${SPLIT:-test_2016_flickr}"
    bash scripts/pipelines/run_multi30k_pipeline.sh ;;
  *)
    echo "[ERROR] Unsupported dataset: $DATASET"
    echo "Use one of: vg, loresmt, ummt, multi30k"
    exit 1 ;;
esac
