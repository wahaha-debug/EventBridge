#!/usr/bin/env python3
"""ACIS continuation of a Qwen3-VL SFT adapter. See docs/acis.md."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from string import ascii_uppercase

import torch
import torch.nn.functional as F

from acis_data import build_questions, load_anchors


BUDGETS = {"charades": (575, 144), "activitynet": (1884, 471)}
OBJECTIVES = ("set", "single", "skip", "iou-soft")


def answer_ids(tokenizer, text):
    """Only the original answer and one end token receive localization loss."""
    eos = tokenizer.eos_token_id
    if eos is None or not text or not text.strip():
        raise ValueError("a nonempty localization answer and EOS token are required")
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if ids and ids[-1] == eos:
        ids.pop()
    if not ids or eos in ids:
        raise ValueError("empty answer or embedded/repeated EOS")
    return ids + [eos]


def letter_ids(tokenizer, count):
    if not 1 <= count <= 26:
        raise ValueError("expected 1 to 26 option letters")
    result = []
    for letter in ascii_uppercase[:count]:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1 or ids[0] in result or ids[0] in getattr(tokenizer, "all_special_ids", ()):
            raise ValueError(f"{letter} must be a distinct single non-special token")
        result.append(ids[0])
    return result


def inverse_loss(logits, question, objective):
    """Logits are restricted to the actual m options for this query."""
    if logits.ndim != 1 or logits.numel() != len(question.accepted):
        raise ValueError("option logits and compatibility mask must align")
    z = logits.float()
    keep = [i for i, ok in enumerate(question.accepted) if ok]
    source = question.source_index
    if not keep or source not in keep:
        raise ValueError("the compatible set must contain the source group")
    if objective == "set":
        if len(keep) == len(z):
            return z[0] * 0.0
        return torch.logsumexp(z, dim=0) - torch.logsumexp(z[keep], dim=0)
    if objective == "skip" and len(keep) != 1:
        return z[0] * 0.0
    log_probs = F.log_softmax(z, dim=0)
    if objective in ("single", "skip"):
        return -log_probs[source]
    if objective == "iou-soft":
        weights = z.new_tensor(question.scores)
        return -(weights * log_probs).sum() / weights.sum()
    raise ValueError(f"unknown inverse objective: {objective}")


def localization_loss(model, inputs, target):
    """One unpadded query. The last prompt token predicts the first answer token."""
    context = inputs["input_ids"]
    if context.ndim != 2 or context.shape[0] != 1 or not target:
        raise ValueError("expected a single prompt and a nonempty token target")
    labels = context.new_tensor(target)
    # Teacher force y[:-1]. No unused logits for the long multimodal prefix.
    sequence = torch.cat((context, labels[:-1].view(1, -1)), dim=1)
    batch = dict(inputs, input_ids=sequence, attention_mask=torch.ones_like(sequence))
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in batch:
            batch[key] = F.pad(batch[key], (0, len(target) - 1), value=0)
    logits = model(**batch, use_cache=False, logits_to_keep=len(target)).logits
    return F.cross_entropy(logits[0, -len(target):].float(), labels, reduction="mean")


def inverse_forward(model, inputs, question, ids, objective):
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
    # No letter is teacher forced. Read the first native assistant position.
    selected = logits[0, -1, ids[:len(question.options)]]
    return inverse_loss(selected, question, objective)


def localization_prompt(anchor):
    if anchor.prompt:
        return anchor.prompt
    return (
        f"Locate the event in the video: {anchor.query} "
        "Return only the start and end times in seconds as: start to end seconds."
    )


def localization_answer(anchor, allow_generated):
    if anchor.answer:
        return anchor.answer
    if not allow_generated:
        raise ValueError(f"{anchor.source_id}: missing original SFT answer. "
                         "Provide answer or use --format-missing-answers for a new run.")
    start, end = anchor.span
    return f"{start} to {end} seconds."


def encode_video_pair(processor, anchor, question, args, device):
    """Decode once, using identical video frames for both conversations."""
    from copy import deepcopy
    from qwen_vl_utils import process_vision_info

    video = {"type": "video", "video": anchor.video_path, "fps": args.fps,
             "max_frames": args.max_frames}

    def chat(prompt):
        return [{"role": "user", "content": [video, {"type": "text", "text": prompt}]}]

    loc = chat(localization_prompt(anchor))
    inv = chat(question.prompt)
    images, pairs, kwargs = process_vision_info(
        loc, image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True, return_video_metadata=True,
    )
    if not pairs or len(pairs) != 1:
        raise ValueError("each anchor requires exactly one video")
    frames, metadata = pairs[0]

    def encode(messages):
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        features = processor(
            text=[prompt], images=images, videos=[frames], video_metadata=[deepcopy(metadata)],
            **kwargs, padding=False, return_tensors="pt",
        )
        return {key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in features.items()}

    return encode(loc), encode(inv)


def language_parameters(model):
    """Fail closed if PEFT exposed any weights outside rank-16 language LoRA."""
    trainable = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_a = name.endswith(".lora_A.default.weight")
        is_b = name.endswith(".lora_B.default.weight")
        if (".language_model.layers." not in name or not (is_a or is_b)
                or parameter.ndim != 2 or parameter.shape[0 if is_a else 1] != 16):
            raise ValueError(f"unexpected trainable parameter: {name}")
        trainable.append(parameter)
    if not trainable:
        raise ValueError("no language LoRA parameters available")
    if model.get_input_embeddings().weight.requires_grad:
        raise ValueError("input embeddings must remain frozen")
    return trainable


def load_locator(args, device):
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    # Match the frozen locator's visual token budget.
    processor.video_processor.size = {
        "shortest_edge": 256 * 32 * 32 * 2, "longest_edge": 4096 * 32 * 32 * 2
    }
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", local_files_only=True
    )
    base.requires_grad_(False)
    if not args.no_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(
        base, str(args.sft_adapter), is_trainable=True, local_files_only=True
    ).to(device)
    model.train()
    base.model.visual.eval()
    language_parameters(model)
    return model, processor


def fit(model, processor, anchors, questions, order, args, device, encode=encode_video_pair):
    """Microbatch size 1. Accumulate gradients over a true macro-query batch."""
    tok = processor.tokenizer
    ids = letter_ids(tok, max(len(q.options) for q in questions))
    targets = [answer_ids(tok, localization_answer(a, args.format_missing_answers))
               for a in anchors]
    parameters = language_parameters(model)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    records = []
    for step, start in enumerate(range(0, len(order), args.batch_size), 1):
        batch = order[start:start + args.batch_size]
        optimizer.zero_grad(set_to_none=True)
        loc_sum = inv_sum = 0.0
        for i in batch:
            loc_inputs, inv_inputs = encode(processor, anchors[i], questions[i], args, device)
            # Separate backwards avoid keeping two long video graphs alive.
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loc = localization_loss(model, loc_inputs, targets[i])
            (loc / len(batch)).backward()
            loc_sum += loc.detach().item()
            del loc, loc_inputs
            # Always run the inverse forward, even in the lambda=0 control.
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                inv = inverse_forward(model, inv_inputs, questions[i], ids, args.objective)
            if args.lambda_set:
                (inv * (args.lambda_set / len(batch))).backward()
            inv_sum += inv.detach().item()
            del inv, inv_inputs
        norm = torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True)
        if not math.isfinite(loc_sum + inv_sum):
            raise FloatingPointError(f"non-finite loss at update {step}")
        optimizer.step()
        record = {"update": step, "queries": len(batch), "loc": loc_sum / len(batch),
                  "inverse": inv_sum / len(batch), "grad_norm": float(norm),
                  "loss": (loc_sum + args.lambda_set * inv_sum) / len(batch)}
        records.append(record)
        print(json.dumps(record), flush=True)
    return records


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True, type=Path, help="fit anchors only, JSON or JSONL")
    parser.add_argument("--dataset", choices=tuple(BUDGETS), required=True)
    parser.add_argument("--model", type=Path, help="local Qwen3-VL base model directory")
    parser.add_argument("--sft-adapter", type=Path, help="local rank-16 language LoRA directory")
    parser.add_argument("--output", type=Path, help="new run directory")
    parser.add_argument("--audit-only", action="store_true", help="inspect data without loading a model")
    parser.add_argument("--heldout-video-ids", type=Path,
                        help="optional JSON array of video IDs excluded from fit")
    parser.add_argument("--require-paper-budget", action="store_true")
    parser.add_argument("--format-missing-answers", action="store_true",
                        help="explicitly synthesize missing localization targets from raw spans")
    parser.add_argument("--objective", choices=OBJECTIVES, default="set")
    parser.add_argument("--lambda-set", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=0.7)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4, help="queries per AdamW update")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--no-checkpointing", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if not args.audit_only and not (args.model and args.sft_adapter and args.output):
        parser.error("training needs --model, --sft-adapter and --output")
    if args.max_frames is None:
        args.max_frames = 128 if args.dataset == "charades" else 64
    if args.max_frames < 2 or args.max_frames % 2 or args.batch_size < 1:
        parser.error("use an even positive frame cap and positive query batch size")
    if not 0 <= args.tau <= 1 or not 0 <= args.seed < 2**32:
        parser.error("tau must be in [0,1] and seed must be an unsigned 32-bit integer")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.fps, args.clip_grad)):
        parser.error("lr, fps and clip-grad must be positive and finite")
    if not all(math.isfinite(x) and x >= 0 for x in (args.lambda_set, args.weight_decay)):
        parser.error("lambda-set and weight-decay must be nonnegative and finite")
    return args


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_run(args):
    anchors = load_anchors(args.fit)
    videos = {a.video_id for a in anchors}
    if args.heldout_video_ids:
        heldout = json.loads(args.heldout_video_ids.read_text(encoding="utf-8-sig"))
        if not isinstance(heldout, list) or any(type(v) not in (int, str) for v in heldout):
            raise ValueError("--heldout-video-ids expects a JSON array of strings or integers")
        if videos & {str(v).strip() for v in heldout}:
            raise ValueError("fit and held-out videos overlap")
    questions = build_questions(anchors, seed=args.seed, tau=args.tau)
    order = sorted(range(len(anchors)), key=lambda i: anchors[i].source_id)
    random.Random(args.seed).shuffle(order)
    ordered_ids = json.dumps([anchors[i].source_id for i in order], separators=(",", ":"))
    budget = (len(anchors), math.ceil(len(anchors) / args.batch_size))
    matches = budget == BUDGETS[args.dataset]
    if args.require_paper_budget and not matches:
        raise ValueError(f"expected query/update counts {BUDGETS[args.dataset]}, got {budget}")
    report = {
        "dataset": args.dataset, "queries": budget[0], "videos": len(videos), "updates": budget[1],
        "matches_query_update_budget": matches, "heldout_ids_checked": bool(args.heldout_video_ids),
        "missing_original_answers": sum(a.answer is None for a in anchors),
        "default_prompts": sum(a.prompt is None for a in anchors),
        "single_option": sum(len(q.options) == 1 for q in questions),
        "multiple_accepted": sum(sum(q.accepted) > 1 for q in questions),
        "zero_set_loss": sum(all(q.accepted) for q in questions),
        "max_options": max(len(q.options) for q in questions),
        "fit_sha256": sha256(args.fit),
        "order_sha256": hashlib.sha256(ordered_ids.encode()).hexdigest(),
        "settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
    }
    return anchors, questions, order, report


def main(argv=None):
    args = parse_args(argv)
    anchors, questions, order, report = prepare_run(args)
    print(json.dumps(report, indent=2), flush=True)
    if args.audit_only:
        return
    for anchor in anchors:
        localization_answer(anchor, args.format_missing_answers)
        if not Path(anchor.video_path).is_file():
            raise FileNotFoundError(f"{anchor.source_id}: local video missing: {anchor.video_path}")
    for file in ("adapter_config.json", "adapter_model.safetensors"):
        report[file + "_sha256"] = sha256(args.sft_adapter / file)
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("training requires BF16 CUDA or explicit --device cpu for small tests")
    if args.output.exists():
        raise FileExistsError("choose a new --output directory for each run")
    from transformers import set_seed
    set_seed(args.seed)
    model, processor = load_locator(args, device)
    report["trainable_parameters"] = sum(p.numel() for p in language_parameters(model))
    args.output.mkdir(parents=True, exist_ok=False)
    records = fit(model, processor, anchors, questions, order, args, device)
    adapter_dir = args.output / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True, save_embedding_layers=False)
    report["output_adapter_sha256"] = sha256(adapter_dir / "adapter_model.safetensors")
    report["history"] = records
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
