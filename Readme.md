# U-MERE and UMERE-Bench

Data and evaluation utilities for **Unconstrained Multimodal Entity and Relation Extraction (U-MERE)**. The task jointly extracts textual and visual entities and their relations from an image–text pair, including entity-only facts and all four relation directions (text–text, text–visual, visual–text, and visual–visual).

## Papers and methods

- **Conference paper — ACM MM 2025:** *U-MERE: Unconstrained Multimodal Entity and Relation Extraction with Collaborative Modeling and Order-Sensitive Optimization*. CMOS is the conference method.
- **Journal extension — under review:** *Granularity-Aware Curriculum Supervision for Unconstrained Multimodal Entity and Relation Extraction*. **GRACE** is our method proposed in this journal extension. The manuscript is currently under review; only its title is listed here.

This release provides the cleaned **UMERE-Bench JSON annotations**, an image download, and **evaluation code**. Model weights, training code, candidate-generation pipelines, training-formatted permutation data, and internal experiment materials are not part of this release.

## Download the dataset

The JSON annotations are available in [`data/`](data/) in this GitHub repository. The same JSON files and the image archive are hosted on [ModelScope](https://modelscope.cn/datasets/StudyAI123123/UMERE-Bench).

- [ModelScope dataset and file browser](https://modelscope.cn/datasets/StudyAI123123/UMERE-Bench/files)
- [Download all 9,473 images (`images.zip`)](https://modelscope.cn/datasets/StudyAI123123/UMERE-Bench/resolve/master/images.zip)
- [Train JSON](data/train.json) · [Dev JSON](data/dev.json) · [Test JSON](data/test.json)
- [Complete cleaned annotations](data/umere_bench_full.json) · [Release metadata and SHA-256 checksums](data/release_info.json)

| Split | Samples | Use |
|---|---:|---|
| Train | 6,631 | Training |
| Dev | 947 | Model selection and development |
| Test | 1,895 | Final evaluation |
| Total | 9,473 | Complete cleaned benchmark |

The 70/10/20 journal split groups samples connected by an identical token sequence or identical image SHA-256 into the same partition. This cleaned release and partition differ from the original conference partition; use the split JSON files above for the results below. Do not concatenate the complete JSON with its split files: they contain the same samples.

```bash
git clone https://github.com/jiaweidoris/U-MERE.git
cd U-MERE
curl -L --fail --retry 3 \
  'https://modelscope.cn/datasets/StudyAI123123/UMERE-Bench/resolve/master/images.zip' -o images.zip
python -m zipfile -e images.zip .
```

After extraction, each annotation's `img_id` points to `images/<img_id>`. The archive contains the 9,473 referenced images, without model files or generated features. You can check downloads against `data/release_info.json`.

### Annotation format

Each split is a UTF-8 JSON array. Each sample has:

- `token`: tokenized input text.
- `img_id`: image filename.
- `label_list`: groups of annotated facts. Each fact has `beg_ent`, `sec_ent`, and `relation`.

An entity contains `name`, `pos`, `tags` (coarse type), and `tags_fine` (fine type). Text spans use zero-based, end-exclusive token offsets. Visual entities use `[OBJn]` identifiers with their annotated bounding boxes in `pos`; the evaluator represents boxes as `{<x1><y1><x2><y2>}` on the annotation coordinate scale (0–100). Entity-only facts have relation and tail fields set to `None`; retain these facts during evaluation. Names, relation labels, and types must follow the provided annotations.

## Task settings and evaluation

| Setting | CLI task | Output |
|---|---|---|
| UQ-MERE-Fine | `fine` | (head, fine type, relation, tail, fine type) |
| UQ-MERE-Coarse | `coarse` | (head, coarse type, relation, tail, coarse type) |
| UT-MERE | `ut` | (head, relation, tail) |

The evaluator reports corpus-level micro precision, recall, and F1 over **all facts**, including `None` entity-only facts. It uses the benchmark's MOM matching, the frozen minimum-cost one-to-one assignment, and an IoU threshold of 0.5 for visual boxes. Type/relation constraints, box-pair matching, and output parsing follow the reported benchmark implementation. Strict exact-string scores are also returned as a separate diagnostic; they are not the MOM numbers in Table 3.

The code requires **Python 3.10+** and only the standard library. It does not require a GPU, model weights, PyTorch, or SciPy.

Write one JSON object per line in your predictions file. `sample_id` is the **zero-based row index within the chosen split**, not the image ID. Supply every split ID exactly once, using an empty prediction for a sample that produces no answer. Missing, duplicate, or out-of-range IDs are rejected instead of silently evaluating a subset. Predictions are joined to the authoritative gold JSON; any gold fields supplied with predictions are ignored.

Example input format (illustrative schema, not a benchmark result):

```json
{"sample_id": "0", "predict": "[[\"Alice\", \"person/politician\", \"None\", \"None\", \"None\"]]"}
```

For `fine`, a combined hierarchical type such as `person/politician` is used; `coarse` uses the coarse type, and `ut` omits both type fields. Predictions may use the supported tuple-string format or a JSON array encoded in `predict`. Empty or unparsable outputs produce no extracted facts and therefore retain their missing-gold penalties; the parser also reports a diagnostic parse-error rate.

```bash
python -m umere_eval \
  --gold data/test.json \
  --predictions predictions_fine.jsonl \
  --task fine \
  --output metrics_fine.json
```

Use `--task coarse` or `--task ut` with the corresponding predictions. Top-level precision/recall/F1 in the output JSON are fractions in [0, 1]; multiply by 100 for the percentage scale in the table. `Avg.` is computed across the three task F1 scores for the same recipe/backbone, not across samples.

```bash
python -m unittest discover -s tests -v
```

## Results — manuscript Table 3

Performance of different training recipes on the **UMERE-Bench Test set**. All values are percentages. `Avg.` denotes mean F1 across UQ-MERE-Fine, UQ-MERE-Coarse, and UT-MERE. **Bold** marks the best value for each metric within each backbone. Values are reproduced from Table 3 of the journal manuscript, including cases where CMOS or SFT scores higher on an individual metric.

| Backbone | Recipe | Fine P | Fine R | Fine F1 | Coarse P | Coarse R | Coarse F1 | UT P | UT R | UT F1 | Avg. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-VL (7B) | SFT | 33.42 | 27.50 | 30.17 | 38.53 | 31.03 | 34.38 | 41.13 | 33.36 | 36.84 | 33.80 |
| Qwen2.5-VL (7B) | CMOS | 36.15 | 27.60 | 31.30 | **43.40** | 31.14 | 36.26 | **46.19** | 33.20 | 38.63 | 35.40 |
| Qwen2.5-VL (7B) | GRACE (Ours) | **36.36** | **28.02** | **31.65** | 43.06 | **31.95** | **36.69** | 45.70 | **33.75** | **38.83** | **35.72** |
| LLaVA-1.5 (7B) | SFT | 30.69 | 24.90 | 27.49 | 34.78 | 28.71 | 31.46 | 36.97 | 30.43 | 33.38 | 30.78 |
| LLaVA-1.5 (7B) | CMOS | 33.87 | 23.39 | 27.67 | 40.18 | 27.72 | 32.81 | **43.07** | 30.32 | 35.59 | 32.02 |
| LLaVA-1.5 (7B) | GRACE (Ours) | **34.16** | **24.97** | **28.85** | **40.49** | **29.16** | **33.90** | 42.76 | **31.05** | **35.98** | **32.91** |
| InternVL3.5 (8B) | SFT | 33.43 | 26.75 | 29.72 | 40.89 | **31.92** | 35.85 | 41.54 | 32.85 | 36.69 | 34.09 |
| InternVL3.5 (8B) | CMOS | 35.92 | 25.78 | 30.02 | **45.08** | 31.76 | **37.27** | 45.97 | 32.87 | 38.33 | 35.21 |
| InternVL3.5 (8B) | GRACE (Ours) | **37.47** | **27.00** | **31.38** | 44.29 | 31.50 | 36.82 | **46.49** | **33.60** | **39.01** | **35.74** |
| GLM-4.1V-Thinking (9B) | SFT | 36.91 | **29.51** | 32.80 | 42.51 | 33.11 | 37.23 | 45.11 | 34.93 | 39.38 | 36.47 |
| GLM-4.1V-Thinking (9B) | CMOS | **39.85** | 29.39 | **33.83** | 45.18 | 33.56 | 38.52 | 47.84 | 34.97 | 40.40 | 37.58 |
| GLM-4.1V-Thinking (9B) | GRACE (Ours) | 39.50 | 29.34 | 33.67 | **46.05** | **34.26** | **39.29** | **48.19** | **35.47** | **40.86** | **37.94** |
| Qwen3-VL (4B) | SFT | 34.93 | 26.84 | 30.36 | 40.88 | 30.88 | 35.18 | 44.07 | 33.01 | 37.75 | 34.43 |
| Qwen3-VL (4B) | CMOS | **38.83** | **28.33** | **32.76** | 43.83 | 31.55 | 36.69 | 47.05 | 33.60 | 39.20 | 36.22 |
| Qwen3-VL (4B) | GRACE (Ours) | 37.61 | 27.78 | 31.95 | **44.46** | **32.39** | **37.47** | **47.25** | **33.67** | **39.32** | **36.25** |
| Qwen3-VL (8B) | SFT | 35.74 | 27.78 | 31.26 | 41.86 | 32.39 | 36.52 | 44.56 | 33.82 | 38.46 | 35.41 |
| Qwen3-VL (8B) | CMOS | 38.76 | 29.15 | 33.27 | 45.89 | 33.27 | 38.57 | **48.02** | 34.52 | 40.17 | 37.34 |
| Qwen3-VL (8B) | GRACE (Ours) | **39.79** | **29.16** | **33.66** | **46.42** | **33.96** | **39.23** | 47.87 | **35.18** | **40.55** | **37.81** |

SFT denotes direct supervised fine-tuning; CMOS denotes the conference recipe evaluated on this cleaned benchmark; GRACE denotes our journal-extension method. These are results under the journal evaluation protocol, not a copy of the original conference table.

## Attribution

Please cite the U-MERE conference paper when using the dataset or evaluation protocol. The journal extension is under review under the title given above; no accepted venue or publication identifier is claimed here. UMERE-Bench was constructed following the FMNERG data source; please acknowledge the original source when using its image/text data. ModelScope license metadata is retained as `Other`, consistent with the existing dataset archive.
