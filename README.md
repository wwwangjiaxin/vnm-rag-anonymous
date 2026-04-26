# VNM-RAG: Controlled Visual Evidence for Low-Resource Multimodal Translation

This repository provides the anonymous code release for **VNM-RAG**, an inference-time framework that treats visual context as **controlled retrieved evidence** rather than as an unrestricted generation signal.

This anonymous release is aligned with the paper configuration: **Qwen3-32B** translation backbone, **CLIP-ViT-H/14** retrieval encoder, **Qwen3-VL-8B** image-description model, **COMET-QE** reranking, neighbor size `k=4`, fusion weight `alpha=0.90`, and gate strictness `lambda=0.20`.

## Reproducibility scope

| Benchmark | Directions | Pipeline |
|---|---:|---|
| WMT24 Visual Genome test/challenge | en->bn/hi/ma/ha | `scripts/pipelines/run_vg_pipeline.sh` |
| LoResMT | en->ha/kr/ti | `scripts/pipelines/run_loresmt_pipeline.sh` |
| UMMT | en->uy | `scripts/pipelines/run_ummt_pipeline.sh` |
| Multi30K | en->de/fr/cs | `scripts/pipelines/run_multi30k_pipeline.sh` |

The official datasets and pretrained checkpoints are not redistributed. See `docs/DATA_FORMAT.md` for the expected local JSONL schema and `docs/REPRODUCIBILITY.md` for the exact paper configuration.

## Method pipeline

1. Build a Visual Neighbor Memory from training image-text pairs in a shared CLIP space.
2. Retrieve text neighbors and fusion neighbors using `s_f(j) = alpha * s_t(j) + (1-alpha) * s_v(j)`.
3. Apply leakage-aware filtering: same-image removal, canonical-caption equality filtering, and near-duplicate caption filtering.
4. Distill filtered text and fusion neighbors into compact copy-constrained strong hints.
5. Generate a short image description with Qwen3-VL-8B and extract local visual keyword hints.
6. Generate three candidates: `y_text`, `y_fusion`, and `y_both`.
7. Use the reliability-calibrated gate to decide whether the text fallback is restored.
8. Use COMET-QE to select the final output among surviving candidates.

## Installation

```bash
conda create -n vnm-rag python=3.10 -y
conda activate vnm-rag
pip install -r requirements.txt
```

The experiments in the paper were run in an offline environment. Set the model paths to local checkpoint directories:

```bash
export CLIP_PATH=/path/to/CLIP-ViT-H-14
export QWEN3VL_PATH=/path/to/Qwen3-VL-8B
export QWEN32B_PATH=/path/to/Qwen3-32B
export QE_CKPT=/path/to/COMET-QE/checkpoint.ckpt
```

## Quick start

Run VG test with the paper defaults:

```bash
bash run.sh \
  --dataset vg \
  --langs "bn hi ma ha" \
  --split test \
  --data-root /path/to/vnm_data \
  --clip-path /path/to/CLIP-ViT-H-14 \
  --vlm-path /path/to/Qwen3-VL-8B \
  --llm-path /path/to/Qwen3-32B \
  --topk 4 \
  --prior-k 4 \
  --alpha 0.90
```

To produce final VNM-RAG outputs with reliability-aware selection, provide the VG-dev-fitted gate thresholds and COMET-QE checkpoint:

```bash
RUN_QE_SELECTION=1 \
GATE_THRESHOLDS_JSON=/path/to/gate_thresholds_lambda020.json \
QE_CKPT=/path/to/comet-qe.ckpt \
bash run.sh --dataset vg --langs "bn hi ma ha" --split test --data-root /path/to/vnm_data
```

## Paper-aligned parameters

| Item | Setting |
|---|---|
| Translation backbone | Qwen3-32B |
| Retrieval encoder | CLIP-ViT-H/14 |
| Image description model | Qwen3-VL-8B |
| Reranker | COMET-QE |
| Neighbor size | `k=4` |
| Fusion weight | `alpha=0.90` |
| Gate strictness | `lambda=0.20` |
| Max input length | 512 tokens |
| Max output length | 128 tokens |
| Decoding | greedy, temperature 0.0, top-p 1.0 |

## Repository layout

```text
configs/main_paper.yaml          Paper-aligned default configuration
docs/DATA_FORMAT.md              Expected local data format
docs/PROMPTS.md                  Prompt templates used by translation modes
docs/REPRODUCIBILITY.md          Exact reproducibility checklist
scripts/vg/                      WMT24 Visual Genome pipeline components
scripts/loresmt/                 LoResMT pipeline components
scripts/ummt/                    UMMT English->Uyghur pipeline components
scripts/multi30k/                Multi30K pipeline components
scripts/gating/                  Gate fitting, gate logging, and COMET-QE final selection
scripts/pipelines/               End-to-end shell pipelines
site/index.html                  Minimal anonymous project page
```

This is an anonymous review release. Model weights, dataset files, generated outputs, and author-identifying metadata are intentionally excluded.


## Final submission use

This repository is intended to be uploaded as the anonymous code release for review.
After uploading it to a private or public GitHub repository, generate an anonymized mirror link and cite that anonymized repository link in the paper. Do not cite a raw GitHub URL that reveals author identity during double-blind review.

