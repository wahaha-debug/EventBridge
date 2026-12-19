# EventBridge

**EventBridge: Learning Event-Interval Correspondence for Multimodal Video Grounding**

EventBridge combines **Annotation-Compatible Inverse Supervision (ACIS)**
for the video locator with **Event-referenced Comparative Refinement (ECR)**
for the interval endpoints.

| Component | What it does | Entry point |
| --- | --- | --- |
| [ACIS](docs/acis.md) | Continues a supervised Qwen3-VL language LoRA using localization and inverse questions | [Train the locator adapter](server_patch/train/train_qwen3_acis.py) |
| [ECR](#train-the-refiner) | Refines both endpoints in one update from frozen features and an initial interval | [Train the refiner](server_patch/train/train_qwen3_c2b.py) |

## Scope

The [ACIS guide](docs/acis.md) includes the fit data format, budget checks,
training commands, matched controls and adapter loading. The sections below
cover the [ECR model](server_patch/train/qwen3_c2b_model.py), cache preparation,
single- and multi-window evaluation, and paired analysis. The refiner retains
the class name `Core2Boundary` and the checkpoint name `core2boundary.pt`.

The ACIS trainer and parts of ECR training were reimplemented from the paper.
The tests use synthetic inputs. Full benchmark scores have not been reproduced
with this release. Initial locator SFT, training splits, video data, features,
predictions and pretrained weights are outside the release.

## ECR quick start

Run from the repository root in a Python environment with PyTorch.
For GPU training, install a PyTorch build compatible with your CUDA runtime
and use a GPU with BF16 support. The CPU tests require no video downloads.

```bash
python -m pip install -r requirements.txt
python -B tests/test_ecr.py
```

The [tests](tests/test_ecr.py) generate temporary inputs, train a small model,
select a checkpoint and confidence threshold, and compare the reloaded
predictions with the development run. They also check the 4,096-dimensional
input configuration and both analysis scripts.

## Inputs

Use UTF-8 JSON arrays, times in seconds and consistent string IDs. Keep fit,
development and benchmark queries disjoint. Reserve the development set from
the training annotations. Use a separate cache for benchmark evaluation.

| File | Contents |
| --- | --- |
| `master.json` | Fit and development records with `source_id`, `video_id`, `query`, `duration`, `gt_span` and `draft_span`. Use a frozen locator to obtain each draft. |
| `fit.json` | Fit query IDs, one object per query, e.g. `{"query_source_id": "q1"}`. The trainer derives the endpoint labels from the target. |
| `dev_baseline.json` | Development records with `source_id`, `video_id`, `query`, `duration`, `pred` and `span`. Here `pred` is the locator interval and `span` is the target. |
| `test_baseline.json` | Same fields for evaluation. The multi-window evaluator accepts a list of target intervals in `span`. |
| `cache/shards/cache_00.pt` | Dictionary with a `videos` mapping keyed by video ID. Each entry contains `frame_tokens` of shape [T, D], `frame_timestamps` of shape [T], and a `queries` mapping from query ID to a [D] tensor. |

Example master record with illustrative values

```json
{"source_id":"q1","video_id":"v1","query":"A person opens a cabinet.","duration":12.0,"gt_span":[2.0,8.0],"draft_span":[2.0,7.0]}
```

The [merge script](server_patch/train/FT_data/data_generation/build_qwen3_c2b_master_from_predictions.py)
matches locator predictions to master records by `source_id`. Verify that every
fit query has a prediction. The [optional Qwen3-VL extractor](server_patch/train/FT_data/data_generation/extract_qwen3_c2b_cache.py)
also needs a `video_path` per record, a local model, CUDA, a Transformers build
with Qwen3-VL, and `qwen-vl-utils` with a video decoder. Install `peft` if using
an adapter. Use a fresh output file for each cache and inspect extraction
errors before training.

```bash
python server_patch/train/FT_data/data_generation/extract_qwen3_c2b_cache.py \
  --datasets data/charades/master.json --model models/Qwen3-VL-8B \
  --shard-index 0 --num-shards 1 --output data/charades/cache/shards/cache_00.pt
```

## Train the refiner

```bash
python server_patch/train/train_qwen3_c2b.py \
  --dataset charades --input-dim 4096 --cache data/charades/cache \
  --fit data/charades/fit.json --master-annotation data/charades/master.json \
  --dev-baseline data/charades/dev_baseline.json --output runs/charades
```

For ActivityNet use `--dataset activitynet` and change all data and output paths.
For distributed training replace `python` with `torchrun --standalone --nproc_per_node=4`
on a four-GPU host with NCCL.

- The Charades and ActivityNet presets run for 2 and 5 epochs respectively.
  The default hidden dimension is 512. AdamW uses a learning rate of 0.0002,
  weight decay of 0.01 and cosine decay.
- This implementation counts batch size in endpoints. The default global
  batch is 512 endpoints (256 paired proposals). An explicit `--batch-size`
  sets the number of endpoints **per process**.
- The trainer sums the left and right cross-entropy losses. It selects the
  epoch and confidence threshold by development mIoU, then R@0.7, then fewer
  harmful updates. Keep the selected settings fixed during evaluation.

## Evaluate

The following Bash example reads the selected threshold from `summary.json`.
Use `eval_qwen3_c2b_multigt_checkpoint.py` for multiple target windows.

```bash
gate=$(python -c 'import json; print(json.load(open("runs/charades/summary.json"))["selected_threshold"])')
python server_patch/train/eval_qwen3_c2b_checkpoint.py \
  --cache data/charades/test_cache --baseline data/charades/test_baseline.json \
  --checkpoint runs/charades/core2boundary.pt --threshold "$gate" \
  --output runs/charades/test_result.json
```

To estimate paired changes from the initial to the refined predictions,
resample whole videos from the single-window results. The second command
groups the changes by initial proposal quality.

```bash
python server_patch/eval/analyze_qwen3_cluster_bootstrap.py \
  --result Charades=runs/charades/test_result.json --output runs/charades/paired.json
python server_patch/eval/analyze_qwen3_c2b_quality.py \
  --input Charades runs/charades/test_result.json \
  --output_json runs/charades/quality.json --output_tex runs/charades/quality.tex
```
