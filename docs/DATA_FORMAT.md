# Expected local data format

The release does not redistribute benchmark data. Convert each benchmark into JSONL files with the fields below.

## Common JSONL schema

```json
{
  "sample_index": 0,
  "image_id": "12345",
  "image_path": "/absolute/or/root-relative/path/to/image.jpg",
  "src_en": "An English source sentence.",
  "tgt": "Reference translation in the target language."
}
```

`image_path` is preferred. If it is absent, scripts try to resolve images from dataset-specific image folders.

## Benchmark-specific locations expected by the release scripts

```text
VG:
  <DATA_ROOT>/kb/<lang>/<lang>_vg_train.jsonl
  <DATA_ROOT>/kb/<lang>/<lang>_vg_dev.jsonl
  <DATA_ROOT>/kb/<lang>/<lang>_vg_test.jsonl
  <DATA_ROOT>/kb/<lang>/<lang>_vg_challenge.jsonl

LoResMT:
  <DATA_ROOT>/hausa_en2ha/kb_en_ha_train.jsonl
  <DATA_ROOT>/hausa_en2ha/en_ha_test.jsonl
  <DATA_ROOT>/kanuri_en2kr/kb_en_kr_train.jsonl
  <DATA_ROOT>/kanuri_en2kr/en_kr_test.jsonl
  <DATA_ROOT>/tigrinya_en2ti/kb_en_ti_train.jsonl
  <DATA_ROOT>/tigrinya_en2ti/en_ti_test.jsonl

UMMT:
  <DATA_ROOT>/kb_ummt_task1/uy/uy_ummt_task1_train.jsonl
  <DATA_ROOT>/kb_ummt_task1/uy/uy_ummt_task1_test.jsonl

Multi30K:
  <DATA_ROOT>/kb_multi30k_task1/<lang>/<lang>_m30k_task1_train.jsonl
  <DATA_ROOT>/kb_multi30k_task1/<lang>/<lang>_m30k_task1_test_2016_flickr.jsonl
```

The training JSONL files are used to build Visual Neighbor Memory. Dev/test/challenge files are used as queries.
