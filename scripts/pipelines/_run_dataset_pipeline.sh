#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-"/path/to/data_root"}
CLIP_PATH=${CLIP_PATH:-"/path/to/CLIP-ViT-H-14"}
QWEN3VL_PATH=${QWEN3VL_PATH:-"/path/to/Qwen3-VL-8B"}
QWEN32B_PATH=${QWEN32B_PATH:-"/path/to/Qwen3-32B"}
QE_CKPT=${QE_CKPT:-""}
GATE_THRESHOLDS_JSON=${GATE_THRESHOLDS_JSON:-""}
TOPK=${TOPK:-4}
PRIOR_K=${PRIOR_K:-4}
ALPHA=${ALPHA:-0.90}
RUN_QE_SELECTION=${RUN_QE_SELECTION:-0}

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

resolve_input_json() {
  local L="$1"
  case "$DATASET" in
    vg) echo "$DATA_ROOT/kb/$L/${L}_vg_${SPLIT}.jsonl" ;;
    loresmt)
      case "$L" in
        ha) echo "$DATA_ROOT/hausa_en2ha/en_ha_${SPLIT}.jsonl" ;;
        kr) echo "$DATA_ROOT/kanuri_en2kr/en_kr_${SPLIT}.jsonl" ;;
        ti) echo "$DATA_ROOT/tigrinya_en2ti/en_ti_${SPLIT}.jsonl" ;;
        *) echo "[ERROR] Unknown LoResMT language $L" >&2; exit 1 ;;
      esac ;;
    ummt) echo "$DATA_ROOT/kb_ummt_task1/$L/${L}_ummt_task1_${SPLIT}.jsonl" ;;
    multi30k) echo "$DATA_ROOT/kb_multi30k_task1/$L/${L}_m30k_task1_${SPLIT}.jsonl" ;;
    *) echo "[ERROR] Unknown dataset $DATASET" >&2; exit 1 ;;
  esac
}

PREFIX="$SCRIPT_DIR"
BUILD="scripts/$SCRIPT_DIR/build_${PREFIX}_clip_index.py"
RETRIEVE="scripts/$SCRIPT_DIR/retrieve_${PREFIX}_neighbors.py"
FILTER="scripts/$SCRIPT_DIR/filter_${PREFIX}_leakage.py"
ADD_DESC="scripts/$SCRIPT_DIR/add_${PREFIX}_image_descriptions.py"
BUILD_KW="scripts/$SCRIPT_DIR/build_${PREFIX}_local_keywords.py"
DISTILL="scripts/$SCRIPT_DIR/distill_${PREFIX}_strong_hints.py"
MERGE="scripts/$SCRIPT_DIR/merge_${PREFIX}_hints.py"
TRANSLATE="scripts/$SCRIPT_DIR/translate_${PREFIX}_candidates.py"

FILTERED_ROOT="$DATA_ROOT/filtered_clip_full_top${TOPK}/retrieved_clip_full"
PRIOR_ROOT="$DATA_ROOT/filtered_clip_full_top${TOPK}/prior_clip_full"
MERGED_ROOT="$DATA_ROOT/filtered_clip_full_top${TOPK}/merged_kw_strong"
TRANS_ROOT="$DATA_ROOT/translations_${DATASET}"
mkdir -p "$DATA_ROOT/gate_logs" "$DATA_ROOT/final_outputs"

for L in $LANGS; do
  "$PYTHON" "$BUILD" --data_root "$DATA_ROOT" --lang "$L" --clip_path "$CLIP_PATH" --index_dir_name "index_clip_full"
  IN_JSON=$(resolve_input_json "$L")
  "$PYTHON" "$RETRIEVE" --data_root "$DATA_ROOT" --lang "$L" --split "$SPLIT" --input_json "$IN_JSON" --mode text --top_k "$TOPK" --clip_path "$CLIP_PATH" --index_dir_name "index_clip_full" --out_dir_name "retrieved_clip_full"
  "$PYTHON" "$RETRIEVE" --data_root "$DATA_ROOT" --lang "$L" --split "$SPLIT" --input_json "$IN_JSON" --mode fusion --alpha "$ALPHA" --top_k "$TOPK" --clip_path "$CLIP_PATH" --index_dir_name "index_clip_full" --out_dir_name "retrieved_clip_full"
done

for L in $LANGS; do
  "$PYTHON" "$FILTER" --data_root "$DATA_ROOT" --lang "$L" --split "$SPLIT" --in_dir_name "retrieved_clip_full" --out_dir_name "filtered_clip_full_top${TOPK}" --topk "$TOPK" --near_dup_threshold 0.85
done

for L in $LANGS; do
  "$PYTHON" "$ADD_DESC" --lang "$L" --split "$SPLIT" --model_path "$QWEN3VL_PATH" --root "$DATA_ROOT" --data_root "$DATA_ROOT" --batch_size 8 --max_new_tokens 96 --resume
  "$PYTHON" "$BUILD_KW" --lang "$L" --split "$SPLIT" --root "$DATA_ROOT" --resume
done

for RET in text fusion; do
  EXTRA_ALPHA=(); [[ "$RET" == "fusion" ]] && EXTRA_ALPHA=(--alpha "$ALPHA")
  "$PYTHON" "$DISTILL" --langs "$(echo $LANGS | tr ' ' ',')" --split "$SPLIT" --retrieval "$RET" "${EXTRA_ALPHA[@]}" --topk "$TOPK" --prior_k "$PRIOR_K" --in_root "$FILTERED_ROOT" --out_root "$PRIOR_ROOT" --model_path "$QWEN32B_PATH" --batch_size 8 --max_new_tokens 96 --temperature 0.0 --top_p 1.0 --resume
done

for L in $LANGS; do
  KW_FILE="$DATA_ROOT/kw_from_vl_desc_fullimg/$L/${SPLIT}.kw.jsonl"
  TEXT_PRIOR="$PRIOR_ROOT/$L/${SPLIT}_from_train_text_top${TOPK}.prior_k${PRIOR_K}.jsonl"
  FUSION_PRIOR="$PRIOR_ROOT/$L/${SPLIT}_from_train_fusion_a$(printf '%.2f' "$ALPHA")_top${TOPK}.prior_k${PRIOR_K}.jsonl"
  MERGED_FILE="$MERGED_ROOT/$L/${SPLIT}_from_train_fusion_a$(printf '%.2f' "$ALPHA")_top${TOPK}.merged.jsonl"
  OUT_DIR="$TRANS_ROOT/$L"; mkdir -p "$OUT_DIR"
  "$PYTHON" "$MERGE" --lang "$L" --split "$SPLIT" --kw_file "$KW_FILE" --strong_file "$FUSION_PRIOR" --out_file "$MERGED_FILE"
  "$PYTHON" "$TRANSLATE" --data_root "$DATA_ROOT" --lang "$L" --split "$SPLIT" --mode strong --model_path "$QWEN32B_PATH" --input "$TEXT_PRIOR" --out_dir "$OUT_DIR" --out_name "${SPLIT}.text_fallback.txt" --max_input_tokens 512 --max_new_tokens 128 --temperature 0.0 --top_p 1.0
  "$PYTHON" "$TRANSLATE" --data_root "$DATA_ROOT" --lang "$L" --split "$SPLIT" --mode strong --model_path "$QWEN32B_PATH" --input "$FUSION_PRIOR" --out_dir "$OUT_DIR" --out_name "${SPLIT}.fusion.txt" --max_input_tokens 512 --max_new_tokens 128 --temperature 0.0 --top_p 1.0
  "$PYTHON" "$TRANSLATE" --data_root "$DATA_ROOT" --lang "$L" --split "$SPLIT" --mode both --model_path "$QWEN32B_PATH" --input "$MERGED_FILE" --out_dir "$OUT_DIR" --out_name "${SPLIT}.both.txt" --max_input_tokens 512 --max_new_tokens 128 --temperature 0.0 --top_p 1.0
done

if [[ "$RUN_QE_SELECTION" == "1" ]]; then
  [[ -n "$GATE_THRESHOLDS_JSON" && -n "$QE_CKPT" ]] || { echo "[ERROR] RUN_QE_SELECTION=1 requires GATE_THRESHOLDS_JSON and QE_CKPT."; exit 1; }
  for L in $LANGS; do
    IN_JSON=$(resolve_input_json "$L")
    MERGED_FILE="$MERGED_ROOT/$L/${SPLIT}_from_train_fusion_a$(printf '%.2f' "$ALPHA")_top${TOPK}.merged.jsonl"
    GATE_LOG="$DATA_ROOT/gate_logs/${DATASET}_${L}_${SPLIT}.jsonl"
    "$PYTHON" scripts/gating/generate_gate_log.py --in_kw_strong_jsonl "$MERGED_FILE" --thresholds_json "$GATE_THRESHOLDS_JSON" --k "$TOPK" --out_log_jsonl "$GATE_LOG"
    "$PYTHON" scripts/gating/select_final_with_gate_and_qe.py --dataset "$DATASET" --data_root "$DATA_ROOT" --lang "$L" --split "$SPLIT" --src_jsonl "$IN_JSON" --gate_log_jsonl "$GATE_LOG" --sys_strong_fusion "$TRANS_ROOT/$L/${SPLIT}.fusion.txt" --sys_both_kw "$TRANS_ROOT/$L/${SPLIT}.both.txt" --sys_text_only "$TRANS_ROOT/$L/${SPLIT}.text_fallback.txt" --qe_ckpt "$QE_CKPT" --bs 32 --use_gpu --out_sys "$DATA_ROOT/final_outputs/${DATASET}_${L}_${SPLIT}.vnm_rag.txt" --out_detail "$DATA_ROOT/final_outputs/${DATASET}_${L}_${SPLIT}.vnm_rag.detail.jsonl"
  done
else
  echo "[INFO] Skipped gate+COMET-QE selection. Set RUN_QE_SELECTION=1 to produce final VNM-RAG outputs."
fi

echo "[DONE] $DATASET pipeline finished."
