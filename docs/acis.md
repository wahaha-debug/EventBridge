# Training the locator with ACIS

[Training entry point](../server_patch/train/train_qwen3_acis.py) · [Question builder](../server_patch/train/acis_data.py)

Annotation-Compatible Inverse Supervision (ACIS) continues a supervised
Qwen3-VL locator from its language LoRA. For each training query the model
predicts the original localization answer and, in a separate forward pass,
selects a description for the annotated interval. Only the inverse prompt
contains the target interval. ECR and its feature cache are never loaded.

## Environment

Use a separate environment for ACIS. The [dependency file](../requirements-acis.txt)
lists the versions used for the CPU integration test. For full training install
the matching CUDA builds of PyTorch and torchvision on a BF16-capable GPU
before installing the remaining dependencies.

```bash
python -m pip install -r requirements-acis.txt
python -B tests/test_acis_data.py
python -B tests/test_acis.py
python -B tests/test_acis_qwen.py
```

The last test builds a tiny random Qwen3-VL and local tokenizer, writes a
synthetic video, trains a rank-16 adapter on CPU, checks which parameters
changed and reloads the saved weights. It runs offline.

## Prepare the inputs

1. Provide a local Qwen3-VL-8B base model and processor, plus its pre-existing
   SFT adapter directory containing `adapter_config.json` and
   `adapter_model.safetensors`. The script checks that every trainable tensor
   belongs to a rank-16 language LoRA projection. The visual encoder, merger,
   input embeddings and output head stay frozen.
2. Use **only localization fit anchors** from the official training split.
   Supply one UTF-8 JSON array or JSONL file per dataset. Times are in seconds.
   Keep query IDs unique and use the same duration and path within a video.
   Paths are local and relative paths resolve from the working directory.
3. Preserve the original localization instruction and answer in `prompt` and
   `answer`, or supply a two-turn `messages` array with user and assistant
   roles. Always provide the original description in `query` when possible.
   The parser also accepts `videos: [path]` and `gt_span` as field aliases.

Illustrative fit records

```json
[
  {"source_id":"q1","video_id":"v1","video_path":"videos/v1.mp4","duration":12,"query":"Open a cabinet.","span":[2.04,5.06],"prompt":"Locate the event: Open a cabinet.","answer":"2.04 to 5.06 seconds."},
  {"source_id":"q2","video_id":"v1","video_path":"videos/v1.mp4","duration":12,"query":"Close the door.","span":[7,10],"prompt":"Locate the event: Close the door.","answer":"7 to 10 seconds."}
]
```

If `prompt` is absent the trainer uses the native locator prompt. Missing
answers stop training unless you explicitly choose `--format-missing-answers`.
That option constructs a new answer from the full-precision span in the form
`start to end seconds.` and may change the supervised target tokens.

## Check the split and budget

```bash
python server_patch/train/train_qwen3_acis.py \
  --dataset charades --fit data/charades/fit_anchors.json \
  --heldout-video-ids data/charades/dev_video_ids.json \
  --audit-only --require-paper-budget
```

The optional held-out file is a JSON array of video IDs, for example
`["v2","v3"]`. The overlap check runs only when supplied. The audit reads
the annotations without opening videos or model files. It reports the number
of questions with zero set loss, missing answers, question counts, and
hashes of the fit file and training order. The budget check verifies counts
only. Matching counts cannot establish that the original split was recovered.

| Preset | Fit queries | Updates | Final batch | Default frame cap |
| --- | ---: | ---: | ---: | ---: |
| `charades` | 575 | 144 | 3 | 128 |
| `activitynet` | 1,884 | 471 | 4 | 64 |

## Run ACIS

```bash
python server_patch/train/train_qwen3_acis.py \
  --dataset charades --fit data/charades/fit_anchors.json \
  --heldout-video-ids data/charades/dev_video_ids.json \
  --model models/Qwen3-VL-8B --sft-adapter models/charades_sft \
  --objective set --lambda-set 0.1 --tau 0.7 --require-paper-budget \
  --output runs/charades_acis
```

For ActivityNet change the dataset, fit file, held-out IDs, SFT adapter,
and output path together. For a custom budget omit `--require-paper-budget`.
Each run requires a new output directory. Training uses one process and one
GPU, with BF16 and activation checkpointing. It decodes each video once per
query at 2 FPS and uses the same frames for the two prompts.

### Loss and matched controls

- Within each video, descriptions are grouped by lowercasing, collapsing
  whitespace and removing terminal periods. A group's score is the maximum
  temporal IoU of the anchor with any original interval in the group.
  The prompt displays one decimal place. Scores use the unrounded annotations.
- At most 26 option letters are used and each must map to one distinct token.
  The inverse loss reads the first assistant-position logits and normalizes
  over the letters present in that question. Set loss is the negative log
  probability mass of groups with score at least the threshold.
- The localization loss averages token cross-entropy over each answer,
  including exactly one end token. The trainer adds the weighted inverse
  loss to each query loss and averages over the actual query batch. Single-option
  and all-compatible questions contribute zero set loss and stay in the divisor.
- Use the same SFT adapter, fit file, seed, batch size and frame settings in
  all controls. The inverse forward pass also runs when the weight is zero.

| Run | Flags | Inverse target |
| --- | --- | --- |
| ACIS (Set) | `--objective set` | Total compatible probability mass |
| VTG-only | `--lambda-set 0` | Zero auxiliary gradient |
| Single | `--objective single` | Source description group |
| Skip | `--objective skip` | Source group only when it is uniquely compatible |
| IoU-soft | `--objective iou-soft` | All group IoUs normalized by their sum |

For sensitivity experiments vary `--lambda-set` or `--tau` while holding other
settings fixed. Use the held-out training split for model choices.

## Outputs and inference

Each run writes a PEFT-compatible adapter in `OUTPUT/adapter/` and a
`summary.json` with settings, file hashes, trainable parameter count and
per-update losses. Load the adapter on the same base model for standard
video-and-query grounding.

```python
import torch
from peft import PeftModel
from transformers import Qwen3VLForConditionalGeneration

base = Qwen3VLForConditionalGeneration.from_pretrained(
    "models/Qwen3-VL-8B", dtype=torch.bfloat16, attn_implementation="sdpa"
)
locator = PeftModel.from_pretrained(base, "runs/charades_acis/adapter").cuda().eval()
```

Use greedy decoding with the localization prompt. Write the predicted
interval to `pred` in the [ECR baseline format](../README.md#inputs).
Keep the original ECR cache, checkpoint and development-selected gate fixed.
The inverse question is used only during adaptation.

## Reconstruction details

This is a paper-based implementation. The historical trainer, exact inverse
prompt, fit manifests and training seed were unavailable. The release uses
seed 42, SHA-256 ordering by seed and query IDs, and a separate deterministic
sample of 25 other groups plus the source if more than 26 groups exist.
The option text comes from the smallest source ID in each group. One shuffled
pass with four queries per optimizer step gives the budgets above. AdamW
uses a constant learning rate of 5e-6, weight decay 0.01 and gradient norm
clipping at 1.0. The seed, sampling rule, frame caps, schedule, decay and
clipping are implementation choices for continuation. Full-size GPU training
and benchmark reproduction have not been verified with this code.
