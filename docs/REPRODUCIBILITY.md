# Reproducibility checklist

## Core settings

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
| Decoding algorithm | greedy decoding |
| Temperature | 0.0 |
| Top-p | 1.0 |
| Hardware used in paper | 1x NVIDIA H100 80GB |

## Candidate generation

The full VNM-RAG system generates three candidates:

1. `y_text`: text-retrieval prior only; used as conservative fallback.
2. `y_fusion`: fusion-retrieval prior.
3. `y_both`: fusion-retrieval prior plus local visual keyword hints.

The reliability gate does not directly select the output. It decides whether `y_text` is restored to the candidate pool. COMET-QE then selects the final output among the surviving candidates.

## Gate calibration

The gate uses five features from the filtered fusion-retrieval evidence: margin, entropy, tail score, lexical overlap, and inter-neighbor agreement. Thresholds are derived from VG development-set quantiles with `lambda=0.20` and then fixed for all evaluation sets.

## Anti-leakage filtering

The release filter removes same-image neighbors when image identifiers are available, exact canonical-caption matches, and near-duplicate captions using character-trigram Jaccard similarity.
