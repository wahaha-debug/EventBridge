#!/usr/bin/env python3
"""Train the frozen-feature ECR refiner.

The paired loss, training helpers, model selection and CPU path are
reimplemented for this release. See README.md for assumptions and inputs.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from draft_state_augmentation import (
    augment_draft_states,
    training_draft_states,
)
from qwen3_c2b_model import (
    Core2Boundary,
    MetadataBoundary,
    SCALE_MULTIPLIERS,
    TokenInteractionCore2Boundary,
    action_space_spec,
    apply_actions,
    apply_boundary_actions,
    move_to_action,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def training_input_sha256(args):
    return {
        "fit": sha256(args.fit),
        "dev_preferences": sha256(args.dev_preferences) if args.dev_preferences else None,
        "dev_baseline": sha256(args.dev_baseline)
        if args.dev_baseline
        else None,
        "master_annotation": sha256(args.master_annotation),
        "protocol_manifest": sha256(args.protocol_manifest)
        if args.protocol_manifest
        else None,
    }


def load_cache(root):
    cache = {}
    shard_root = Path(root) / "shards"
    paths = sorted(shard_root.glob("cache_*.pt"))
    if not paths:
        paths = sorted(shard_root.glob("part_*.pt"))
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=True)
        overlap = set(cache) & set(shard["videos"])
        if overlap:
            raise ValueError(f"duplicate videos across cache shards: {len(overlap)}")
        cache.update(shard["videos"])
    if not cache or any("error" in value for value in cache.values()):
        raise ValueError(f"empty or failed feature cache: {shard_root}")
    return cache


def query_cache_features(video, query_id):
    if query_id not in video["queries"]:
        query_id = str(query_id)
    if "query_frame_tokens" in video:
        frames = video["query_frame_tokens"][query_id]
        timestamps = video["query_frame_timestamps"][query_id]
    else:
        frames = video["frame_tokens"]
        timestamps = video["frame_timestamps"]
    return frames, timestamps, video["queries"][query_id]


def infer_cache_input_dim(cache):
    dimensions = set()
    for video_id, video in cache.items():
        queries = video.get("queries", {})
        if not queries:
            raise ValueError(f"cache video has no query tokens: {video_id}")
        for query_id, query in queries.items():
            frame_tokens, timestamps, _ = query_cache_features(video, query_id)
            if frame_tokens.ndim != 2 or not frame_tokens.shape[0]:
                raise ValueError(f"invalid frame tokens for {video_id}/{query_id}")
            if timestamps.ndim != 1 or len(timestamps) != len(frame_tokens):
                raise ValueError(f"invalid timestamps for {video_id}/{query_id}")
            dimensions.add(int(frame_tokens.shape[-1]))
            if query.ndim != 1:
                raise ValueError(f"invalid query token for {query_id}")
            dimensions.add(int(query.shape[-1]))
    if len(dimensions) != 1:
        raise ValueError(f"cache token dimensions disagree: {sorted(dimensions)}")
    return dimensions.pop()


class PreferenceDataset(Dataset):
    def __init__(self, path, cache):
        self.rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        self.cache = cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        video = self.cache[row["video_id"]]
        query_id = row["query_source_id"]
        frame_tokens, timestamps, query = query_cache_features(video, query_id)
        return {
            "frame_tokens": frame_tokens,
            "timestamps": timestamps,
            "query": query,
            "span": torch.tensor(row["draft_span"], dtype=torch.float32),
            "side": 0 if row["boundary_side"] == "left" else 1,
            "label": move_to_action(
                row["boundary_side"], row["chosen_move"]
            ),
        }


def segment_iou(prediction, target):
    intersection = max(
        0.0,
        min(prediction[1], target[1]) - max(prediction[0], target[0]),
    )
    union = max(prediction[1], target[1]) - min(prediction[0], target[0])
    return intersection / union if union > 0 else 0.0


def maximum_segment_iou(prediction, targets):
    return max(segment_iou(prediction, target) for target in targets)


def canonical_span(value):
    if len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if len(value) != 2:
        raise ValueError(f"invalid span: {value}")
    return list(map(float, value))


def canonical_spans(value):
    if len(value) == 2 and all(isinstance(item, (int, float)) for item in value):
        return [canonical_span(value)]
    if not value:
        raise ValueError("empty ground-truth spans")
    return [canonical_span(span) for span in value]


def stable_video_key(video_id):
    return int.from_bytes(
        hashlib.sha256(str(video_id).encode("utf-8")).digest()[:8], "big"
    ) & ((1 << 63) - 1)


def closest_target(draft, targets):
    return max(
        targets,
        key=lambda target: (
            segment_iou(draft, target),
            -abs(target[0] - draft[0]) - abs(target[1] - draft[1]),
        ),
    )


def row_targets(row):
    if "gt_spans" in row:
        return canonical_spans(row["gt_spans"])
    if "gt" in row:
        return canonical_spans(row["gt"])
    return canonical_spans(row["gt_span"])


def side_class_statistics(rows, num_actions, power, label_mode):
    counts = torch.zeros(2, num_actions)
    for row in rows:
        if label_mode == "oracle":
            side = int(row["side"])
            label = int(row["label"])
        else:
            side = 0 if row["boundary_side"] == "left" else 1
            label = move_to_action(
                row["boundary_side"], row["chosen_move"]
            )
        counts[side, label] += 1
    totals = counts.sum(dim=1, keepdim=True)
    weights = (
        totals / (num_actions * counts.clamp_min(1))
    ).pow(power)
    return counts, weights


def joint_class_statistics(rows, power):
    counts = torch.zeros(9)
    for row in rows:
        counts[int(row["label"])] += 1
    weights = (
        counts.sum() / (len(counts) * counts.clamp_min(1))
    ).pow(power)
    return counts, weights


def select_oracle_candidate(candidates, keep_action, min_gain_to_move):
    best = max(
        candidates,
        key=lambda item: (
            item[0],
            item[1] == keep_action,
            -abs(item[1] - keep_action),
            -abs(item[2] - 1),
        ),
    )
    keep = max(
        (item for item in candidates if item[1] == keep_action),
        key=lambda item: (-abs(item[2] - 1), item[0]),
    )
    if best[1] != keep_action and best[0] - keep[0] < min_gain_to_move:
        return keep
    return best


class OracleActionDataset(Dataset):
    def __init__(
        self,
        preference_path,
        master_path,
        cache,
        action_space="direction3",
        train_states=1,
        min_gain_to_move=0.0,
        draft_state_policy="neighborhood",
    ):
        preferences = json.loads(Path(preference_path).read_text(encoding="utf-8-sig"))
        query_ids = sorted({row["query_source_id"] for row in preferences})
        master = {
            row["source_id"]: row
            for row in json.loads(Path(master_path).read_text(encoding="utf-8-sig"))
        }
        self.master = master
        self.rows = []
        self.cache = cache
        self.action_space = action_space
        num_actions, keep_action = action_space_spec(action_space)
        for query_id in query_ids:
            row = master[query_id]
            targets = canonical_spans(
                row.get("gt_spans", row.get("gt_span"))
            )
            states = training_draft_states(
                row["draft_span"],
                row["duration"],
                train_states,
                draft_state_policy,
            )
            for state_name, draft in states:
                for side in (0, 1):
                    candidates = []
                    for action in range(num_actions):
                        scales = (
                            range(len(SCALE_MULTIPLIERS))
                            if action_space == "factorized"
                            and action != keep_action
                            else (1,)
                        )
                        for scale in scales:
                            left = action if side == 0 else keep_action
                            right = action if side == 1 else keep_action
                            left_scale = scale if side == 0 else 1
                            right_scale = scale if side == 1 else 1
                            refined = apply_boundary_actions(
                                draft,
                                left,
                                right,
                                row["duration"],
                                action_space,
                                left_scale,
                                right_scale,
                            )
                            candidates.append(
                                (
                                    maximum_segment_iou(refined, targets),
                                    action,
                                    scale,
                                )
                            )
                    base_iou = maximum_segment_iou(draft, targets)
                    action_ious = [
                        max(
                            value
                            for value, candidate_action, _ in candidates
                            if candidate_action == action
                        )
                        for action in range(num_actions)
                    ]
                    best_iou, label, scale_label = select_oracle_candidate(
                        candidates,
                        keep_action,
                        min_gain_to_move,
                    )
                    self.rows.append(
                        {
                            "query_source_id": query_id,
                            "video_id": row["video_id"],
                            "draft_span": draft,
                            "training_state": state_name,
                            "side": side,
                            "label": label,
                            "scale_label": scale_label,
                            "value_targets": [
                                value - base_iou for value in action_ious
                            ],
                            "oracle_gain": best_iou - base_iou,
                        }
                    )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        video = self.cache[row["video_id"]]
        master = self.master[row["query_source_id"]]
        targets = canonical_spans(
            master.get("gt_spans", master.get("gt_span"))
        )
        frame_tokens, timestamps, query = query_cache_features(
            video, row["query_source_id"]
        )
        example = {
            "frame_tokens": frame_tokens,
            "timestamps": timestamps,
            "query": query,
            "span": torch.tensor(row["draft_span"], dtype=torch.float32),
            "side": row["side"],
            "label": row["label"],
            "scale_label": row["scale_label"],
            "value_targets": row["value_targets"],
            "gt_span": torch.tensor(
                closest_target(row["draft_span"], targets),
                dtype=torch.float32,
            ),
            "duration": float(master["duration"]),
            "video_key": stable_video_key(row["video_id"]),
        }
        if "saliency_targets" in master:
            clip_seconds = float(master["saliency_clip_seconds"])
            clip_targets = dict(
                zip(master["saliency_clip_ids"], master["saliency_targets"])
            )
            clip_ids = torch.floor(
                timestamps.float() / clip_seconds
            ).to(torch.long)
            example["saliency_target"] = torch.tensor(
                [clip_targets.get(int(clip_id), 0.0) for clip_id in clip_ids],
                dtype=torch.float32,
            )
            example["saliency_mask"] = torch.ones_like(
                clip_ids, dtype=torch.bool
            )
        return example


class JointOracleActionDataset(Dataset):
    """One query state per sample with a coupled 3x3 boundary label."""

    def __init__(
        self,
        preference_path,
        master_path,
        cache,
        train_states=1,
        min_gain_to_move=0.0,
        draft_state_policy="neighborhood",
    ):
        preferences = json.loads(Path(preference_path).read_text(encoding="utf-8-sig"))
        query_ids = sorted({row["query_source_id"] for row in preferences})
        self.master = {
            row["source_id"]: row
            for row in json.loads(Path(master_path).read_text(encoding="utf-8-sig"))
        }
        self.cache = cache
        self.rows = []
        keep_label = 4
        for query_id in query_ids:
            row = self.master[query_id]
            targets = canonical_spans(
                row.get("gt_spans", row.get("gt_span"))
            )
            states = training_draft_states(
                row["draft_span"],
                row["duration"],
                train_states,
                draft_state_policy,
            )
            for state_name, draft in states:
                candidates = []
                for left_action in range(3):
                    for right_action in range(3):
                        refined = apply_actions(
                            draft,
                            left_action,
                            right_action,
                            row["duration"],
                        )
                        label = left_action * 3 + right_action
                        candidates.append(
                            (
                                maximum_segment_iou(refined, targets),
                                label,
                                refined,
                            )
                        )
                keep_iou = next(
                    score
                    for score, label, _ in candidates
                    if label == keep_label
                )
                best_iou, label, _ = max(
                    candidates,
                    key=lambda item: (
                        item[0],
                        item[1] == keep_label,
                        -(
                            int(item[1] // 3 != 1)
                            + int(item[1] % 3 != 1)
                        ),
                        -abs(item[1] // 3 - 1)
                        - abs(item[1] % 3 - 1),
                    ),
                )
                if (
                    label != keep_label
                    and best_iou - keep_iou < min_gain_to_move
                ):
                    label = keep_label
                    best_iou = keep_iou
                self.rows.append(
                    {
                        "query_source_id": query_id,
                        "video_id": row["video_id"],
                        "draft_span": draft,
                        "training_state": state_name,
                        "side": 0,
                        "label": label,
                        "oracle_gain": best_iou - keep_iou,
                    }
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        video = self.cache[row["video_id"]]
        master = self.master[row["query_source_id"]]
        targets = canonical_spans(
            master.get("gt_spans", master.get("gt_span"))
        )
        frame_tokens, timestamps, query = query_cache_features(
            video, row["query_source_id"]
        )
        return {
            "frame_tokens": frame_tokens,
            "timestamps": timestamps,
            "query": query,
            "span": torch.tensor(row["draft_span"], dtype=torch.float32),
            "side": 0,
            "label": row["label"],
            "scale_label": 1,
            "gt_span": torch.tensor(
                closest_target(row["draft_span"], targets),
                dtype=torch.float32,
            ),
            "duration": float(master["duration"]),
        }


def collate(rows):
    batch = len(rows)
    maximum = max(len(row["timestamps"]) for row in rows)
    dimension = rows[0]["frame_tokens"].shape[-1]
    frames = torch.zeros(batch, maximum, dimension, dtype=rows[0]["frame_tokens"].dtype)
    times = torch.zeros(batch, maximum, dtype=torch.float32)
    valid = torch.zeros(batch, maximum, dtype=torch.bool)
    saliency_target = torch.zeros(batch, maximum, dtype=torch.float32)
    saliency_mask = torch.zeros(batch, maximum, dtype=torch.bool)
    for index, row in enumerate(rows):
        length = len(row["timestamps"])
        frames[index, :length] = row["frame_tokens"]
        times[index, :length] = row["timestamps"]
        valid[index, :length] = True
        if "saliency_target" in row:
            if len(row["saliency_target"]) != length:
                raise ValueError("saliency/frame timestamp length mismatch")
            saliency_target[index, :length] = row["saliency_target"]
            saliency_mask[index, :length] = row["saliency_mask"]
    spans = torch.stack([row["span"] for row in rows])
    return {
        "frame_tokens": frames,
        "timestamps": times,
        "valid_mask": valid,
        "query": torch.stack([row["query"] for row in rows]),
        "start": spans[:, 0],
        "end": spans[:, 1],
        "side": torch.tensor([row["side"] for row in rows]),
        "label": torch.tensor([row["label"] for row in rows]),
        "scale_label": torch.tensor(
            [row.get("scale_label", 1) for row in rows]
        ),
        "value_targets": torch.tensor(
            [
                row.get("value_targets", [0.0, 0.0, 0.0])
                for row in rows
            ],
            dtype=torch.float32,
        ),
        "gt_span": torch.stack(
            [row.get("gt_span", row["span"]) for row in rows]
        ),
        "duration": torch.tensor(
            [
                row.get("duration", float(row["timestamps"][-1]))
                for row in rows
            ],
            dtype=torch.float32,
        ),
        "saliency_target": saliency_target,
        "saliency_mask": saliency_mask,
        "video_key": torch.tensor(
            [row.get("video_key", 0) for row in rows], dtype=torch.long
        ),
        "counterfactual": torch.zeros(batch, dtype=torch.bool),
    }


def to_device(batch, device):
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    return {key: value.to(device=device, non_blocking=True,
                          dtype=dtype if key in ("frame_tokens", "query") else value.dtype)
            for key, value in batch.items()}


def append_shuffled_keep_examples(
    batch,
    ratio,
    keep_action,
    generator,
):
    """Append temporally shuffled visual inputs supervised as KEEP."""
    if ratio <= 0:
        return batch, 0
    original_count = int(batch["label"].shape[0])
    counterfactual_count = max(1, round(original_count * ratio))
    selected = torch.randperm(
        original_count,
        device=batch["label"].device,
        generator=generator,
    )[:counterfactual_count]
    augmented = {
        key: torch.cat([value, value[selected]], dim=0)
        for key, value in batch.items()
    }
    shuffled = batch["frame_tokens"][selected].clone()
    valid = batch["valid_mask"][selected]
    for index in range(counterfactual_count):
        length = int(valid[index].sum().item())
        if length <= 1:
            continue
        perm = torch.randperm(length, generator=generator, device=shuffled.device)
        shuffled[index, :length] = shuffled[index, perm]
    tail = slice(original_count, None)
    augmented["frame_tokens"][tail] = shuffled
    augmented["label"][tail] = keep_action
    augmented["counterfactual"][tail] = True
    return augmented, counterfactual_count


def _valid_interval(span, duration):
    return (len(span) == 2 and all(math.isfinite(x) for x in span)
            and 0 <= span[0] < span[1] <= duration + 1e-6)


def prediction_rows(path, master):
    """Align a frozen baseline or repeated endpoint preferences by query ID."""
    result = {}
    for item in json.loads(Path(path).read_text(encoding="utf-8-sig")):
        preference = "query_source_id" in item and "pred" not in item
        sid = item["query_source_id"] if preference else item["source_id"]
        meta = master[sid]
        video = item.get("video_id", meta.get("video_id"))
        duration = float(item.get("duration", meta.get("duration")))
        if (not math.isfinite(duration) or duration <= 0 or video is None
                or abs(duration - float(meta.get("duration", duration))) > 1e-4
                or video != meta.get("video_id", video)):
            raise ValueError(f"bad metadata or video mismatch for {sid}")
        if preference:
            raw = item.get("draft_span", meta.get("draft_span"))
        else:
            if not any(k in item for k in ("pred", "draft", "draft_span")):
                raise ValueError(f"missing baseline proposal for {sid}")
            raw = item.get("pred", item.get("draft", item.get("draft_span")))
        targets = row_targets(meta)
        if not all(_valid_interval(t, duration) for t in targets):
            raise ValueError(f"invalid target for {sid}")
        try:
            draft = canonical_span(raw)
            valid = _valid_interval(draft, duration)
        except (TypeError, ValueError, IndexError):
            valid = False
        row = dict(source_id=sid, video_id=video, duration=duration,
                   query=meta.get("query", item.get("query", "")),
                   gt=targets[0], gt_spans=targets, draft=draft if valid else None)
        if not valid:
            row["skipped_invalid_base"] = True
        if sid in result and (not preference or result[sid] != row):
            raise ValueError(f"duplicate or inconsistent development prediction: {sid}")
        result[sid] = row
    if not result:
        raise ValueError(f"empty evaluation input: {path}")
    return list(result.values())


def metrics(ious):
    if not ious:
        raise ValueError("cannot evaluate an empty split")
    return {
        "mIoU": 100.0 * sum(ious) / len(ious),
        **{f"R@{t:.1f}": 100.0 * sum(v >= t for v in ious) / len(ious)
           for t in (0.3, 0.5, 0.7)},
    }


@torch.inference_mode()
def infer(model, rows, cache, device, batch_size):
    """One shared forward pass for both heads. Never feed targets into the model."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = torch.device(device)
    dtype = next(model.parameters(), torch.empty(0)).dtype
    logits = {}
    was_training = model.training
    model.eval()
    try:
        for offset in range(0, len(rows), batch_size):
            block = [r for r in rows[offset:offset + batch_size]
                     if not r.get("skipped_invalid_base")]
            if not block:
                continue
            samples = []
            for row in block:
                sid, vid = row["source_id"], row["video_id"]
                feature_id = row.get("intervention_feature_source_id", sid)
                feature_video = row.get("intervention_feature_video_id", vid)
                query_id = row.get("intervention_query_source_id", sid)
                query_video = row.get("intervention_query_video_id", vid)
                frames, times, _ = query_cache_features(cache[feature_video], feature_id)
                queries = cache[query_video]["queries"]
                query = queries[query_id if query_id in queries else str(query_id)]
                samples.append(dict(frame_tokens=frames, timestamps=times, query=query,
                                    span=torch.tensor(row["draft"], dtype=torch.float32),
                                    side=0, label=1))
            batch = to_device(collate(samples), device)
            spans = {"start": batch["start"], "end": batch["end"],
                     "query": batch["query"].to(dtype)}
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and dtype == torch.bfloat16):
                output = model(batch["frame_tokens"].to(dtype), batch["timestamps"],
                               batch["valid_mask"], spans)
            heads = [tensor.float().cpu() for tensor in output]
            if any(not torch.isfinite(head).all() for head in heads):
                raise FloatingPointError("non-finite prediction logits")
            for i, row in enumerate(block):
                sid = row["source_id"]
                if sid in logits:
                    raise ValueError(f"duplicate inference query {sid}")
                logits[sid] = tuple(head[i] for head in heads)
    finally:
        model.train(was_training)
    return logits


def _decode(heads, threshold, action_space, mode):
    _, keep = action_space_spec(action_space)
    if mode == "joint":
        prob = heads[0].float().softmax(-1)
        score, label = float(prob.max()), int(prob.argmax())
        if score < threshold:
            label = 4
        left, right = divmod(label, 3)
        return dict(left_action=left, right_action=right,
                    joint_action=label, joint_confidence=score)
    result = {}
    for side, name in enumerate(("left", "right")):
        values = heads[side].float()
        if mode == "value":
            score = float(values.max())
            result[name + "_predicted_gain"] = score
            action = int(values.argmax()) if score > threshold else keep
        else:
            prob = values.softmax(-1)
            score = float(prob.max())
            result[name + "_confidence"] = score
            action = int(prob.argmax()) if score >= threshold else keep
        result[name + "_action"] = action
        result[name + "_scale"] = int(heads[side + 2].argmax()) if action_space == "factorized" else 1
    return result


def _evaluate(rows, outputs, threshold, action_space, mode):
    base_ious, new_ious, predictions = [], [], []
    changes = dict(none=0, left_only=0, right_only=0, both=0)
    helped = hurt = 0
    for row in rows:
        draft = row["draft"]
        if row.get("skipped_invalid_base"):
            base_ious.append(0.0)
            new_ious.append(0.0)
            changes["none"] += 1
            predictions.append({**row, "pred": draft})
            continue
        decision = _decode(outputs[row["source_id"]], threshold, action_space, mode)
        pred = apply_boundary_actions(
            draft, decision["left_action"], decision["right_action"],
            row["duration"], action_space, decision.get("left_scale", 1),
            decision.get("right_scale", 1),
        )
        targets = row_targets(row)
        before = maximum_segment_iou(draft, targets)
        after = maximum_segment_iou(pred, targets)
        base_ious.append(before)
        new_ious.append(after)
        key = ("none", "left_only", "right_only", "both")[
            int(pred[0] != draft[0]) + 2 * int(pred[1] != draft[1])]
        changes[key] += 1
        helped += after > before + 1e-9
        hurt += after + 1e-9 < before
        predictions.append({**row, **decision, "pred": pred})
    base, ours = metrics(base_ious), metrics(new_ious)
    changed = len(rows) - changes["none"]
    return dict(threshold=threshold, base=base, ours=ours,
                delta={k: ours[k] - base[k] for k in base},
                changed=changed, helped=helped, hurt=hurt,
                helped_over_hurt=helped / max(hurt, 1),
                hurt_over_changed=hurt / max(changed, 1),
                endpoint_changes=changes, predictions=predictions)


def evaluate(rows, logits, threshold, action_space="direction3", min_gain_to_move=0.0):
    # min_gain_to_move affects oracle labels only, never model decisions.
    return _evaluate(rows, logits, threshold, action_space, "classification")


def evaluate_joint(rows, logits, threshold):
    return _evaluate(rows, logits, threshold, "direction3", "joint")


def evaluate_value(rows, values, threshold, action_space="direction3"):
    return _evaluate(rows, values, threshold, action_space, "value")


def _utility_values(logits, temperature, action_space):
    return {key: tuple(utility_distribution_values(side, temperature, action_space)
                       for side in heads[:2]) for key, heads in logits.items()}


def evaluate_utility_distribution(rows, logits, threshold, temperature, action_space="direction3"):
    return evaluate_value(rows, _utility_values(logits, temperature, action_space),
                          threshold, action_space)


def _side_diagnostics(rows, logits, threshold, action_space, min_gain, mode):
    count, keep = action_space_spec(action_space)
    names = ("expand", "keep", "shrink") if count == 3 else tuple(map(str, range(count)))
    stats = {}
    for side, name in enumerate(("left", "right")):
        table = [[0] * count for _ in range(count)]
        for row in rows:
            if row.get("skipped_invalid_base"):
                continue
            decision = _decode(logits[row["source_id"]], threshold, action_space, mode)
            candidates = []
            targets = row_targets(row)
            for label in range(count):
                scales = range(3) if action_space == "factorized" and label != keep else (1,)
                for scale in scales:
                    left, right = (keep, label) if side else (label, keep)
                    pred = apply_boundary_actions(row["draft"], left, right, row["duration"],
                                                  action_space, 1 if side else scale,
                                                  scale if side else 1)
                    candidates.append((maximum_segment_iou(pred, targets), label, scale))
            _, truth, _ = select_oracle_candidate(candidates, keep, min_gain)
            table[truth][decision[name + "_action"]] += 1
        totals = list(map(sum, table))
        n = sum(totals)
        correct = sum(table[i][i] for i in range(count))
        unit = 100.0 / max(n, 1)
        stats[name] = dict(
            accuracy=correct * unit, majority_accuracy=max(totals) * unit,
            margin_over_majority=(correct - max(totals)) * unit,
            correct=correct, total=n, oracle_counts=totals,
            predicted_counts=list(map(sum, zip(*table))),
            confusion_truth_rows_pred_columns=table,
            per_action_recall={k:100.0 * table[i][i] / max(1, totals[i])
                               for i, k in enumerate(names)},
        )
    return stats


def side_action_diagnostics(rows, logits, threshold, action_space="direction3", min_gain_to_move=0.0):
    return _side_diagnostics(rows, logits, threshold, action_space, min_gain_to_move, "classification")


def side_value_diagnostics(rows, values, threshold, action_space="direction3", min_gain_to_move=0.0):
    return _side_diagnostics(rows, values, threshold, action_space, min_gain_to_move, "value")


def append_cross_modal_mismatches(batch, ratio, generator):
    """Append one query swap and one visual swap per sampled anchor."""
    keys = batch["video_key"]
    n = len(keys)
    if ratio <= 0 or n < 2 or not (keys != keys[0]).any():
        return batch, 0
    k = min(n, max(1, round(n * ratio)))
    anchors = torch.randperm(n, device=keys.device, generator=generator)[:k]
    eligible = keys[anchors, None] != keys[None, :]
    donors = torch.multinomial(
        eligible.float(), 1, generator=generator
    ).squeeze(1)
    augmented = {
        key: torch.cat([value, value[anchors], value[anchors]], dim=0)
        for key, value in batch.items()
    }
    augmented["query"][n:n + k] = batch["query"][donors]
    # Resample donor features onto the anchor's valid frame grid. Preserve
    # its timestamps, duration and draft so only the visual evidence changes.
    lengths = batch["valid_mask"].sum(dim=1)
    positions = torch.arange(batch["valid_mask"].shape[1], device=keys.device)
    relative = positions[None, :] / (lengths[anchors, None] - 1).clamp_min(1)
    indices = (relative.clamp_max(1) * (lengths[donors, None] - 1)).round().long()
    swapped = batch["frame_tokens"][donors[:, None], indices]
    augmented["frame_tokens"][n + k:] = swapped.masked_fill(
        ~batch["valid_mask"][anchors, :, None], 0
    )
    augmented["counterfactual"][n:] = True
    return augmented, 2 * k


def predicted_action_benefit(batch, actions):
    """Oracle targets already encode each unilateral move's max-IoU gain."""
    gains = batch["value_targets"].gather(1, actions.long()[:, None])
    return gains.squeeze(1) > 1e-9


def balanced_binary_loss(logits, targets):
    """Average the available class means, including single-class batches."""
    targets = targets.float()
    losses = F.binary_cross_entropy_with_logits(
        logits.float(), targets, reduction="none"
    )
    positive = targets > 0.5
    weights = torch.where(
        positive,
        positive.sum().float().clamp_min(1).reciprocal(),
        (~positive).sum().float().clamp_min(1).reciprocal(),
    )
    return (losses * weights).sum() / weights.sum().clamp_min(1e-8)


def ordered_transition_loss(
    support_logits, batch, transition_target="gt_membership",
    saliency_positive_weight_cap=8.0,
):
    """Supervise valid frames in the selected endpoint's ordered bins."""
    start, end = batch["start"], batch["end"]
    step = (0.15 * (end - start)).clamp(1.0, 4.0)
    boundary = torch.where(batch["side"] == 0, start, end)
    times = batch["timestamps"]
    mask = batch["valid_mask"] & ((times - boundary[:, None]).abs() <= step[:, None])
    mask = mask & ~batch["counterfactual"][:, None]
    if transition_target == "gt_membership":
        left, right = batch["gt_span"].unbind(dim=-1)
        targets = (times >= left[:, None]) & (times <= right[:, None])
    elif transition_target == "qv_saliency":
        mask = mask & batch["saliency_mask"]
        targets = batch["saliency_target"]
    else:
        raise ValueError(f"unknown transition target: {transition_target}")
    logits = support_logits.float()[mask]
    if not logits.numel():
        return logits.sum()
    targets = targets[mask].float()
    pos_weight = None
    if transition_target == "qv_saliency":
        pos_weight = ((1 - targets).sum() / targets.sum().clamp_min(1)).clamp(
            1.0, saliency_positive_weight_cap
        )
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)


def utility_distribution_loss(logits, value_targets, temperature):
    """Cross-entropy with the soft oracle action distribution."""
    if not 0 < temperature < float("inf"):
        raise ValueError("utility temperature must be positive and finite")
    targets = (value_targets.float() / temperature).softmax(dim=-1)
    return -(targets * logits.float().log_softmax(dim=-1)).sum(dim=-1).mean()


def utility_distribution_values(logits, temperature, action_space="direction3"):
    """Convert action log odds against KEEP back to delta-IoU units."""
    if not 0 < temperature < float("inf"):
        raise ValueError("utility temperature must be positive and finite")
    num_actions, keep = action_space_spec(action_space)
    if logits.shape[-1] != num_actions:
        raise ValueError("utility logits/action space mismatch")
    values = logits.float()
    return temperature * (values - values[..., keep:keep + 1])


class PairedEndpoints(Dataset):
    """Use both labels for one draft in one forward pass."""
    def __init__(self, source):
        self.source = source
        if len(source) % 2:
            raise ValueError("incomplete pair of oracle endpoints")
        for i in range(0, len(source), 2):
            left, right = source.rows[i:i+2]
            if (left["side"], right["side"]) != (0, 1) or any(
                left[k] != right[k] for k in ("query_source_id", "training_state", "draft_span")
            ):
                raise ValueError(f"unpaired endpoint labels at {i}")

    def __len__(self):
        return len(self.source) // 2

    def __getitem__(self, i):
        sample = self.source[2*i]
        sample["right_label"] = self.source.rows[2*i + 1]["label"]
        return sample


def collate_pairs(rows):
    batch = collate(rows)
    batch["right_label"] = torch.tensor([r["right_label"] for r in rows])
    return batch


def paired_endpoint_loss(outputs, left_label, right_label):
    """Paper Eq. L_ref. Sum two cross-entropies, each averaged over proposals."""
    return F.cross_entropy(outputs[0].float(), left_label) + F.cross_entropy(
        outputs[1].float(), right_label
    )


def _compact(result):
    return {k: v for k, v in result.items() if k != "predictions"}


def _select_epoch(args, model, dev, cache, device, joint_actions):
    logits = infer(model, dev, cache, device, args.eval_batch_size)
    candidates = threshold_candidates(args, dev, logits, joint_actions)
    best = max(candidates, key=lambda entry: threshold_candidate_rank(entry, args.threshold_selection))
    return best, candidates, logits


def _candidate_thresholds(args):
    if args.fixed_threshold is not None:
        return (args.fixed_threshold,)
    if args.objective in ("value", "utility_distribution"):
        return (0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1)
    if args.objective in ("refineability", "causal_refineability"):
        return tuple(i / 10 for i in range(10))
    return (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.92, 0.94, 0.95,
            0.96, 0.97, 0.98, 0.99, 0.995)


def threshold_candidates(args, dev, dev_logits, joint_actions):
    threshold_grid = _candidate_thresholds(args)
    if args.objective == "value":
        candidates = [
            evaluate_value(dev, dev_logits, value, args.action_space)
            for value in threshold_grid
        ]
    elif args.objective == "utility_distribution":
        candidates = [
            evaluate_utility_distribution(
                dev,
                dev_logits,
                value,
                args.utility_temperature,
                args.action_space,
            )
            for value in threshold_grid
        ]
    elif args.objective in ("refineability", "causal_refineability"):
        candidates = [
            evaluate_refineability(
                dev,
                dev_logits,
                value,
                args.action_threshold,
                args.action_space,
            )
            for value in threshold_grid
        ]
    elif joint_actions:
        candidates = [
            evaluate_joint(dev, dev_logits, value)
            for value in threshold_grid
        ]
    else:
        candidates = [
            evaluate(
                dev,
                dev_logits,
                value,
                args.action_space,
                args.min_gain_to_move,
            )
            for value in threshold_grid
        ]
    return candidates


def evaluate_refineability(
    rows,
    outputs,
    gate_threshold,
    action_threshold=0.5,
    action_space="direction3",
):
    if action_space != "direction3":
        raise ValueError("refineability currently requires direction3")
    base_ious = []
    refined_ious = []
    changed = helped = hurt = 0
    predictions = []
    _, keep_action = action_space_spec(action_space)
    for row in rows:
        if row.get("skipped_invalid_base"):
            base_ious.append(0.0)
            refined_ious.append(0.0)
            predictions.append({**row, "pred": row["draft"]})
            continue
        values = outputs[row["source_id"]]
        left, right, left_gate, right_gate = values
        actions = []
        confidences = []
        gate_probabilities = []
        for direction, gate in ((left, left_gate), (right, right_gate)):
            probabilities = direction.softmax(-1)
            action = int(probabilities.argmax())
            confidence = float(probabilities[action])
            gate_probability = float(gate.sigmoid())
            if confidence < action_threshold or gate_probability < gate_threshold:
                action = keep_action
            actions.append(action)
            confidences.append(confidence)
            gate_probabilities.append(gate_probability)
        refined = apply_boundary_actions(
            row["draft"],
            actions[0],
            actions[1],
            row["duration"],
            action_space,
        )
        targets = row_targets(row)
        base_iou = maximum_segment_iou(row["draft"], targets)
        refined_iou = maximum_segment_iou(refined, targets)
        base_ious.append(base_iou)
        refined_ious.append(refined_iou)
        is_changed = refined != row["draft"]
        changed += is_changed
        helped += is_changed and refined_iou > base_iou + 1e-9
        hurt += is_changed and refined_iou + 1e-9 < base_iou
        predictions.append(
            {
                **row,
                "pred": refined,
                "left_action": actions[0],
                "right_action": actions[1],
                "left_confidence": confidences[0],
                "right_confidence": confidences[1],
                "left_refineability": gate_probabilities[0],
                "right_refineability": gate_probabilities[1],
            }
        )
    base = metrics(base_ious)
    ours = metrics(refined_ious)
    return {
        "threshold": gate_threshold,
        "action_threshold": action_threshold,
        "base": base,
        "ours": ours,
        "delta": {key: ours[key] - base[key] for key in base},
        "changed": changed,
        "helped": helped,
        "hurt": hurt,
        "helped_over_hurt": helped / max(hurt, 1),
        "predictions": predictions,
    }


THRESHOLD_METRICS = ("mIoU", "R@0.3", "R@0.5", "R@0.7")


def threshold_candidate_rank(item, mode):
    """Return the preregistered dev-only confidence-threshold ordering."""
    if mode == "miou_first":
        return (
            float(item["ours"]["mIoU"]),
            float(item["ours"]["R@0.7"]),
            -int(item["hurt"]),
        )
    if mode == "balanced_delta":
        deltas = [float(item["delta"][key]) for key in THRESHOLD_METRICS]
        return (
            sum(value > 0.0 for value in deltas),
            min(deltas),
            float(item["delta"]["mIoU"]),
            float(item["delta"]["R@0.7"]),
            -int(item["hurt"]),
            -float(item["threshold"]),
        )
    raise ValueError(f"unsupported threshold selection: {mode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--dev-preferences")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dataset", choices=("charades", "activitynet"), default="charades",
                        help="Controls the default epoch budget (2/5); no dataset download.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--fixed-threshold", type=float, default=None,
                        help="Optionally fix the gate before training. Default: dev search.")
    parser.add_argument("--last-epoch-only", action="store_true",
                        help="Compatibility mode: evaluate just the final epoch.")
    parser.add_argument("--unpaired-endpoints", action="store_true",
                        help="Use the legacy shuffled endpoint-mean classification loss.")
    parser.add_argument("--dev-baseline")
    parser.add_argument("--master-annotation", required=True)
    parser.add_argument("--protocol-manifest")
    parser.add_argument("--pilot-baseline")
    parser.add_argument("--output", required=True)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument(
        "--input-dim",
        type=int,
        default=None,
        help="Expected cache token dimension; inferred when omitted.",
    )
    parser.add_argument(
        "--backbone-label",
        default="Qwen3-VL-8B",
        help="Descriptive frozen-backbone label stored in result metadata.",
    )
    parser.add_argument(
        "--model-type", choices=("visual", "metadata"), default="visual"
    )
    parser.add_argument(
        "--visual-architecture",
        choices=(
            "pooled",
            "token_interaction",
            "token_interaction_canonical",
            "token_interaction_phase",
            "token_interaction_joint",
        ),
        default="pooled",
    )
    parser.add_argument(
        "--core-pooling",
        choices=("attention", "mean", "none"),
        default="attention",
        help="Event-core aggregation used by the visual model.",
    )
    parser.add_argument(
        "--no-outside",
        action="store_true",
        help="Remove boundary-outside visual evidence.",
    )
    parser.add_argument(
        "--shared-heads",
        action="store_true",
        help="Share parameters between the left and right boundary heads.",
    )
    parser.add_argument(
        "--geometry-fusion",
        action="store_true",
        help=(
            "Append the metadata control's GT-free temporal geometry to "
            "each pooled visual boundary feature."
        ),
    )
    parser.add_argument(
        "--contrast-only",
        action="store_true",
        help=(
            "Restrict token-interaction heads to core/boundary contrasts, "
            "local interaction, and presence masks."
        ),
    )
    parser.add_argument(
        "--causal-action-only",
        action="store_true",
        help=(
            "Restrict pooled action heads to explicit core/boundary "
            "contrasts, cosine support, and presence masks."
        ),
    )
    parser.add_argument(
        "--ordered-evidence-only",
        action="store_true",
        help=(
            "Predict actions only from four canonical outside-to-inside "
            "event-support bins and their presence masks."
        ),
    )
    parser.add_argument(
        "--ordered-vector-evidence",
        action="store_true",
        help=(
            "Predict actions from four canonical frame-core vector bins, "
            "event-support logits, and presence masks."
        ),
    )
    parser.add_argument(
        "--transition-loss-weight",
        type=float,
        default=0.0,
        help="Weight for local frame event-membership BCE.",
    )
    parser.add_argument(
        "--transition-target",
        choices=("gt_membership", "qv_saliency"),
        default="gt_membership",
        help="Frame-support target used by an ordered-evidence model.",
    )
    parser.add_argument(
        "--saliency-positive-weight-cap",
        type=float,
        default=8.0,
        help="Maximum positive-frame reweighting for QV saliency BCE.",
    )
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Endpoint rows per rank; two per draft in paired mode. "
                             "Defaults to 512 endpoint rows globally.")
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--label-mode", choices=("preference", "oracle"), default="oracle"
    )
    parser.add_argument(
        "--action-space",
        choices=("direction3", "delta7", "factorized"),
        default="direction3",
    )
    parser.add_argument("--class-weight-power", type=float, default=0.0)
    parser.add_argument(
        "--train-states",
        type=int,
        choices=(1, 9),
        default=1,
        help="Number of GT-independent draft-neighborhood states per query.",
    )
    parser.add_argument(
        "--draft-state-policy",
        choices=("neighborhood", "repeat_base"),
        default="neighborhood",
        help=(
            "Use diverse boundary-neighborhood states or repeat the base "
            "draft to match their per-query sample count."
        ),
    )
    parser.add_argument(
        "--objective",
        choices=(
            "classification",
            "value",
            "utility_distribution",
            "refineability",
            "causal_refineability",
        ),
        default="classification",
        help=(
            "Single objective for action classes, candidate delta-IoU values, "
            "or a utility-calibrated action distribution."
        ),
    )
    parser.add_argument(
        "--utility-temperature",
        type=float,
        default=0.05,
        help=(
            "Delta-IoU temperature for utility-distribution soft targets; "
            "also converts predicted log-odds back to utility units."
        ),
    )
    parser.add_argument(
        "--init-checkpoint",
        help=(
            "Compatible action checkpoint used for classification warm-start, "
            "or the frozen action checkpoint required by refineability."
        ),
    )
    parser.add_argument(
        "--action-threshold",
        type=float,
        default=0.5,
        help="Frozen action confidence threshold for refineability training.",
    )
    parser.add_argument(
        "--min-gain-to-move",
        type=float,
        default=0.0,
        help="Train keep unless the oracle move improves IoU by this margin.",
    )
    parser.add_argument(
        "--threshold-selection",
        choices=("miou_first", "balanced_delta"),
        default="miou_first",
        help=(
            "Dev-only confidence-threshold ranking. balanced_delta first "
            "maximizes the number of positive metric deltas and then the "
            "worst delta across mIoU/R@0.3/R@0.5/R@0.7."
        ),
    )
    parser.add_argument(
        "--shuffled-keep-ratio",
        type=float,
        default=0.0,
        help=(
            "Append this fraction of temporally shuffled visual examples "
            "with KEEP labels to the same classification CE batch."
        ),
    )
    parser.add_argument(
        "--shuffled-keep-seed",
        type=int,
        default=2027,
        help="Training RNG seed for shuffled-evidence KEEP examples.",
    )
    parser.add_argument(
        "--causal-mismatch-ratio",
        type=float,
        default=0.0,
        help=(
            "For causal refineability, append this fraction each of "
            "cross-video query and visual mismatches as negative evidence."
        ),
    )
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if not args.dev_baseline and not args.dev_preferences:
        parser.error("provide --dev-baseline or --dev-preferences for held-out selection")
    if args.epochs is None:
        args.epochs = 2 if args.dataset == "charades" else 5
    if args.epochs < 1 or args.eval_batch_size < 1:
        parser.error("epochs and evaluation batch size must be positive")
    if args.fixed_threshold is not None and not 0 <= args.fixed_threshold <= 1:
        parser.error("fixed threshold must be in [0, 1]")
    if args.objective.endswith("refineability") and args.model_type != "visual":
        parser.error("refineability requires a visual model")
    if args.label_mode == "preference" and args.action_space != "direction3":
        parser.error("preference labels require direction3")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("invalid learning rate or weight decay")
    if args.action_space == "factorized" and args.label_mode != "oracle":
        parser.error("factorized action space requires oracle labels")
    if args.objective in ("value", "utility_distribution") and (
        args.label_mode != "oracle"
        or args.action_space not in ("direction3", "delta7")
    ):
        parser.error(
            "value objectives require oracle direction3/delta7 training"
        )
    if args.utility_temperature <= 0:
        parser.error("utility temperature must be positive")
    if args.objective in ("refineability", "causal_refineability") and (
        args.label_mode != "oracle"
        or args.action_space != "direction3"
        or not args.init_checkpoint
    ):
        parser.error(
            "refineability requires oracle direction3 and init checkpoint"
        )
    if args.min_gain_to_move < 0:
        parser.error("min gain to move must be nonnegative")
    if not 0.0 <= args.shuffled_keep_ratio <= 1.0:
        parser.error("shuffled keep ratio must be in [0, 1]")
    if not 0.0 <= args.causal_mismatch_ratio <= 1.0:
        parser.error("causal mismatch ratio must be in [0, 1]")
    if args.causal_mismatch_ratio and not (
        args.objective == "causal_refineability"
        or (args.objective == "classification" and args.causal_action_only)
    ):
        parser.error(
            "causal mismatch examples require a causal gate or action head"
        )
    if args.shuffled_keep_ratio and (
        args.model_type != "visual"
        or not args.visual_architecture.startswith("token_interaction")
        or args.objective != "classification"
        or args.action_space != "direction3"
    ):
        parser.error(
            "shuffled KEEP examples require visual token-interaction "
            "direction3 classification"
        )
    if args.geometry_fusion and (
        args.model_type != "visual" or args.visual_architecture != "pooled"
    ):
        parser.error("geometry fusion requires the pooled visual model")
    if args.causal_action_only and (
        args.model_type != "visual"
        or args.visual_architecture != "pooled"
        or args.objective != "classification"
        or args.action_space != "direction3"
        or args.geometry_fusion
    ):
        parser.error(
            "causal action-only requires pooled visual direction3 "
            "classification without geometry fusion"
        )
    if args.contrast_only and (
        args.model_type != "visual"
        or not args.visual_architecture.startswith("token_interaction")
    ):
        parser.error("contrast-only requires a visual token-interaction model")
    uses_ordered_evidence = (
        args.ordered_evidence_only or args.ordered_vector_evidence
    )
    if args.ordered_evidence_only and args.ordered_vector_evidence:
        parser.error("select only one ordered evidence representation")
    if uses_ordered_evidence and (
        args.model_type != "visual"
        or args.visual_architecture != "token_interaction_canonical"
        or args.objective not in (
            "classification", "value", "utility_distribution"
        )
        or args.action_space != "direction3"
        or args.contrast_only
        or args.no_outside
        or args.transition_loss_weight <= 0
    ):
        parser.error(
            "ordered evidence requires canonical visual direction3 "
            "classification/value/utility-distribution, positive transition "
            "loss, and no contrast-only"
        )
    if args.transition_loss_weight < 0:
        parser.error("transition loss weight must be nonnegative")
    if args.transition_loss_weight and not uses_ordered_evidence:
        parser.error(
            "transition loss requires the ordered evidence-only architecture"
        )
    if args.transition_target == "qv_saliency" and (
        not uses_ordered_evidence
        or args.model_type != "visual"
        or args.shuffled_keep_ratio
    ):
        parser.error(
            "QV saliency targets require visual ordered evidence without "
            "shuffled-frame augmentation"
        )
    if args.saliency_positive_weight_cap < 1:
        parser.error("saliency positive weight cap must be at least 1")
    joint_actions = args.visual_architecture == "token_interaction_joint"
    token_action_spaces = (
        ("direction3",)
        if joint_actions or uses_ordered_evidence
        else ("direction3", "delta7")
    )
    token_objective_supported = (
        args.objective == "classification"
        if joint_actions
        else args.objective in (
            "classification", "value", "utility_distribution"
        )
    )
    if args.visual_architecture.startswith("token_interaction") and (
        args.action_space not in token_action_spaces
        or not token_objective_supported
    ):
        parser.error(
            "unsupported token-interaction action space/objective"
        )

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            parser.error("the paper GPU path requires BF16 support; use --device cpu for tests")
    if world_size > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    if args.num_workers is None:
        args.num_workers = 4 if use_cuda and os.name != "nt" else 0
    if args.batch_size is None:
        if 512 % world_size:
            parser.error("set --batch-size explicitly for this world size")
        args.batch_size = 512 // world_size
    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("invalid batch size or worker count")
    paired = (args.label_mode == "oracle" and args.action_space == "direction3"
              and args.objective == "classification" and not joint_actions
              and not uses_ordered_evidence and not args.shuffled_keep_ratio
              and not args.causal_mismatch_ratio and not args.class_weight_power
              and not args.unpaired_endpoints)
    if paired and args.batch_size % 2:
        parser.error("paired --batch-size counts endpoints; specify a positive even number")
    precision = "bfloat16" if use_cuda else "float32"
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    master_rows = json.loads(Path(args.master_annotation).read_text(encoding="utf-8-sig"))
    master = {r["source_id"]: r for r in master_rows}
    if len(master) != len(master_rows):
        raise ValueError("duplicate source_id in master annotations")
    fit = json.loads(Path(args.fit).read_text(encoding="utf-8-sig"))
    fit_ids = {item["query_source_id"] for item in fit}
    if not fit_ids:
        raise ValueError("empty fit split")
    dev = prediction_rows(args.dev_baseline or args.dev_preferences, master)
    if fit_ids.intersection(r["source_id"] for r in dev):
        raise ValueError("fit and dev overlap by source_id")
    if args.dev_preferences and args.dev_baseline:
        prefs = json.loads(Path(args.dev_preferences).read_text(encoding="utf-8-sig"))
        declared = {r.get("query_source_id", r.get("source_id")) for r in prefs}
        if {r["source_id"] for r in dev} != declared:
            raise ValueError("dev baseline and preference query IDs disagree")
    if all(r.get("skipped_invalid_base") for r in dev):
        raise ValueError("no valid development proposals")
    for sid in fit_ids:
        row = master[sid]
        duration = float(row["duration"])
        if (not math.isfinite(duration) or duration <= 0 or
                not _valid_interval(canonical_span(row["draft_span"]), duration)
                or not all(_valid_interval(t, duration) for t in row_targets(row))):
            raise ValueError(f"invalid fit annotation for {sid}")
    cache = load_cache(args.cache)
    cache_input_dim = infer_cache_input_dim(cache)
    if args.input_dim is None:
        args.input_dim = cache_input_dim
    elif args.input_dim != cache_input_dim:
        raise ValueError(
            f"input dimension mismatch: requested {args.input_dim}, "
            f"cache contains {cache_input_dim}"
        )
    if args.input_dim <= 0:
        parser.error("input dim must be positive")
    num_actions, keep_action = action_space_spec(args.action_space)
    if joint_actions:
        dataset = JointOracleActionDataset(
            args.fit,
            args.master_annotation,
            cache,
            args.train_states,
            args.min_gain_to_move,
            args.draft_state_policy,
        )
    elif args.label_mode == "oracle":
        dataset = OracleActionDataset(
            args.fit,
            args.master_annotation,
            cache,
            args.action_space,
            args.train_states,
            args.min_gain_to_move,
            args.draft_state_policy,
        )
    else:
        dataset = PreferenceDataset(args.fit, cache)
    training_data = PairedEndpoints(dataset) if paired else dataset
    sampler = (
        DistributedSampler(
            training_data, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
        )
        if world_size > 1
        else None
    )
    loader = DataLoader(
        training_data,
        batch_size=args.batch_size // 2 if paired else args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        collate_fn=collate_pairs if paired else collate,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        persistent_workers=args.num_workers > 0,
    )
    if args.model_type == "visual":
        if args.visual_architecture.startswith("token_interaction"):
            model = TokenInteractionCore2Boundary(
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                num_actions=num_actions,
                core_pooling=args.core_pooling,
                use_outside=not args.no_outside,
                shared_heads=args.shared_heads,
                canonical_boundaries=(
                    args.visual_architecture
                    == "token_interaction_canonical"
                ),
                shared_transition=(
                    args.visual_architecture
                    == "token_interaction_canonical"
                ),
                phase_core=(
                    args.visual_architecture
                    == "token_interaction_phase"
                ),
                joint_actions=joint_actions,
                contrast_only=args.contrast_only,
                ordered_evidence_only=args.ordered_evidence_only,
                ordered_vector_evidence=args.ordered_vector_evidence,
            )
        else:
            model = Core2Boundary(
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                num_actions=num_actions,
                factorized=args.action_space == "factorized",
                core_pooling=args.core_pooling,
                use_outside=not args.no_outside,
                shared_heads=args.shared_heads,
                refineability=args.objective in (
                    "refineability", "causal_refineability"
                ),
                causal_refineability=(
                    args.objective == "causal_refineability"
                ),
                causal_refineability_version=2,
                causal_action_only=args.causal_action_only,
                use_geometry=args.geometry_fusion,
            )
    else:
        model = MetadataBoundary(
            hidden_dim=args.hidden_dim,
            num_actions=num_actions,
            factorized=args.action_space == "factorized",
            joint_actions=joint_actions,
        )
    init_checkpoint_sha256 = (
        hashlib.sha256(Path(args.init_checkpoint).read_bytes()).hexdigest()
        if args.init_checkpoint
        else None
    )
    if args.objective == "classification" and args.init_checkpoint:
        initial = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=True
        )
        compatibility = {
            "model_type": args.model_type,
            "visual_architecture": args.visual_architecture,
            "input_dim": args.input_dim,
            "hidden_dim": args.hidden_dim,
            "action_space": args.action_space,
            "num_actions": num_actions,
            "core_pooling": args.core_pooling,
            "use_outside": not args.no_outside,
            "shared_heads": args.shared_heads,
            "use_geometry": args.geometry_fusion,
            "contrast_only": args.contrast_only,
            "causal_action_only": args.causal_action_only,
            "ordered_evidence_only": args.ordered_evidence_only,
            "ordered_vector_evidence": args.ordered_vector_evidence,
            "objective": "classification",
        }
        mismatches = {
            key: (
                initial.get(key, 4096 if key == "input_dim" else None),
                expected,
            )
            for key, expected in compatibility.items()
            if initial.get(
                key,
                4096
                if key == "input_dim"
                else False
                if key in (
                    "ordered_evidence_only",
                    "ordered_vector_evidence",
                )
                else None,
            )
            != expected
        }
        if mismatches:
            raise ValueError(
                f"incompatible classification init checkpoint: {mismatches}"
            )
        model.load_state_dict(initial["state_dict"], strict=True)
    elif args.objective in ("refineability", "causal_refineability"):
        initial = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=True
        )
        missing, unexpected = model.load_state_dict(
            initial["state_dict"], strict=False
        )
        expected_missing = {
            "left_refine_head.0.weight",
            "left_refine_head.0.bias",
            "left_refine_head.1.weight",
            "left_refine_head.1.bias",
            "left_refine_head.4.weight",
            "left_refine_head.4.bias",
            "right_refine_head.0.weight",
            "right_refine_head.0.bias",
            "right_refine_head.1.weight",
            "right_refine_head.1.bias",
            "right_refine_head.4.weight",
            "right_refine_head.4.bias",
        }
        if set(missing) != expected_missing or unexpected:
            raise ValueError(
                f"unexpected init mismatch missing={missing} "
                f"unexpected={unexpected}"
            )
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "refine_head" in name
    model = model.to(device=device, dtype=torch.bfloat16 if use_cuda else torch.float32)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank] if use_cuda else None)

    if joint_actions:
        class_counts, class_weights = joint_class_statistics(
            dataset.rows,
            args.class_weight_power,
        )
    else:
        class_counts, class_weights = side_class_statistics(
            dataset.rows,
            num_actions,
            args.class_weight_power,
            args.label_mode,
        )
    class_weights = class_weights.to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, args.epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps
    )
    shuffle_generator = torch.Generator(device=device)
    shuffle_generator.manual_seed(args.shuffled_keep_seed + rank)
    counterfactual_examples_seen = 0

    history = []
    best_rank, best_state = None, None
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        if args.objective in ("refineability", "causal_refineability"):
            frozen = model.module if hasattr(model, "module") else model
            frozen.visual_projection.eval()
            frozen.query_projection.eval()
            frozen.left_head.eval()
            frozen.right_head.eval()
        running = 0.0
        running_action = 0.0
        running_transition = 0.0
        for step, batch in enumerate(loader):
            batch = to_device(batch, device)
            batch, counterfactual_count = append_shuffled_keep_examples(
                batch,
                args.shuffled_keep_ratio,
                4 if joint_actions else keep_action,
                shuffle_generator,
            )
            counterfactual_examples_seen += counterfactual_count
            if args.objective == "causal_refineability" or (
                args.objective == "classification"
                and args.causal_action_only
            ):
                batch, mismatch_count = append_cross_modal_mismatches(
                    batch,
                    args.causal_mismatch_ratio,
                    shuffle_generator,
                )
                counterfactual_examples_seen += mismatch_count
                if args.causal_action_only:
                    batch["label"] = batch["label"].masked_fill(
                        batch["counterfactual"], keep_action
                    )
            spans = {
                "query": batch["query"],
                "start": batch["start"],
                "end": batch["end"],
            }
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                model_kwargs = (
                    {"return_aux": True}
                    if uses_ordered_evidence
                    else {}
                )
                outputs = model(
                    batch["frame_tokens"],
                    batch["timestamps"],
                    batch["valid_mask"],
                    spans,
                    **model_kwargs,
                )
                selected = (
                    outputs[0]
                    if joint_actions
                    else torch.where(
                        batch["side"][:, None] == 0,
                        outputs[0],
                        outputs[1],
                    )
                )
                if paired:
                    loss = paired_endpoint_loss(outputs, batch["label"], batch["right_label"])
                elif args.objective in (
                    "refineability", "causal_refineability"
                ):
                    probabilities = selected.float().softmax(-1)
                    confidences, actions = probabilities.max(dim=-1)
                    moving = (actions != 1) & (
                        confidences >= args.action_threshold
                    )
                    gate_logits = torch.where(
                        batch["side"] == 0,
                        outputs[2],
                        outputs[3],
                    ).float()
                    targets = predicted_action_benefit(
                        batch, actions
                    ).to(torch.float32)
                    if args.objective == "causal_refineability":
                        targets = targets.masked_fill(
                            batch["counterfactual"], 0.0
                        )
                    if moving.any():
                        loss = balanced_binary_loss(
                            gate_logits[moving],
                            targets[moving],
                        )
                    else:
                        loss = gate_logits.sum() * 0.0
                elif args.objective in ("value", "utility_distribution"):
                    if selected.shape != batch["value_targets"].shape:
                        raise ValueError(
                            "value prediction/target shape mismatch: "
                            f"{tuple(selected.shape)} vs "
                            f"{tuple(batch['value_targets'].shape)}"
                        )
                    value_loss = (
                        F.smooth_l1_loss(
                            selected.float(), batch["value_targets"]
                        )
                        if args.objective == "value"
                        else utility_distribution_loss(
                            selected,
                            batch["value_targets"],
                            args.utility_temperature,
                        )
                    )
                    loss = value_loss
                    if uses_ordered_evidence:
                        transition_loss = ordered_transition_loss(
                            outputs[2],
                            batch,
                            args.transition_target,
                            args.saliency_positive_weight_cap,
                        )
                        loss = (
                            value_loss
                            + args.transition_loss_weight * transition_loss
                        )
                        running_action += float(value_loss.detach())
                        running_transition += float(transition_loss.detach())
                else:
                    direction_losses = F.cross_entropy(
                        selected.float(),
                        batch["label"],
                        reduction="none",
                    )
                    sample_weights = (
                        class_weights[batch["label"]]
                        if joint_actions
                        else class_weights[
                            batch["side"], batch["label"]
                        ]
                    )
                    direction_loss = (
                        direction_losses * sample_weights
                    ).sum() / sample_weights.sum().clamp_min(1e-6)
                    loss = direction_loss
                    if uses_ordered_evidence:
                        transition_loss = ordered_transition_loss(
                            outputs[2],
                            batch,
                            args.transition_target,
                            args.saliency_positive_weight_cap,
                        )
                        loss = (
                            direction_loss
                            + args.transition_loss_weight * transition_loss
                        )
                        running_action += float(direction_loss.detach())
                        running_transition += float(
                            transition_loss.detach()
                        )
                if (
                    args.objective == "classification"
                    and args.action_space == "factorized"
                ):
                    selected_scale = torch.where(
                        batch["side"][:, None] == 0,
                        outputs[2],
                        outputs[3],
                    )
                    moving = batch["label"] != 1
                    if moving.any():
                        scale_loss = F.cross_entropy(
                            selected_scale[moving].float(),
                            batch["scale_label"][moving],
                        )
                    else:
                        scale_loss = selected_scale.sum() * 0.0
                    loss = direction_loss + scale_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
        if rank == 0:
            print(
                f"epoch={epoch + 1}/{args.epochs} "
                f"loss={running / len(loader):.6f} "
                + (
                    f"action={running_action / len(loader):.6f} "
                    f"transition={running_transition / len(loader):.6f} "
                    if uses_ordered_evidence
                    else ""
                )
                + f"lr={scheduler.get_last_lr()[0]:.3e}",
                flush=True,
            )

        if args.last_epoch_only and epoch + 1 < args.epochs:
            continue
        if rank == 0:
            bare_model = model.module if hasattr(model, "module") else model
            current, trials, held_out = _select_epoch(
                args, bare_model, dev, cache, device, joint_actions
            )
            ordering = threshold_candidate_rank(current, args.threshold_selection)
            history.append({"epoch": epoch + 1, "loss": running / len(loader),
                            "selected": _compact(current),
                            "thresholds": [_compact(t) for t in trials]})
            if best_rank is None or ordering > best_rank:
                best_rank, selected_epoch = ordering, epoch + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in bare_model.state_dict().items()}
                best, candidates, dev_logits = current, trials, held_out
            print(f"dev epoch={epoch+1} threshold={current['threshold']:.4g} "
                  f"mIoU={current['ours']['mIoU']:.4f} selected_epoch={selected_epoch}",
                  flush=True)
        if world_size > 1:
            dist.barrier()
    if rank == 0:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        bare_model = model.module if hasattr(model, "module") else model
        bare_model.load_state_dict(best_state, strict=True)
        input_sha256 = training_input_sha256(args)
        metadata = {
            "implementation": "eventbridge_ecr_reconstruction_v1",
            "dataset_preset": args.dataset,
            "torch_version": str(torch.__version__),
            "device": str(device),
            "selected_epoch": selected_epoch,
            "selected_threshold": best["threshold"],
            "threshold_selection": args.threshold_selection,
            "fixed_threshold": args.fixed_threshold,
            "selection_scope": "last_epoch" if args.last_epoch_only else "all_epochs",
            "paired_endpoints": paired,
            "global_batch_size": world_size * args.batch_size,
            "batch_unit": "joint_proposals" if joint_actions else "endpoints",
            "proposals_per_global_batch": world_size * args.batch_size // 2 if paired else None,
        }
        (output / "dev_epoch_search.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
        (output / "dev_predictions.json").write_text(
            json.dumps(best["predictions"], indent=2) + "\n", encoding="utf-8"
        )
        checkpoint_path = output / "core2boundary.pt"
        torch.save(
            {
                **metadata,
                "state_dict": best_state,
                "input_dim": args.input_dim,
                "backbone_label": args.backbone_label,
                "hidden_dim": args.hidden_dim,
                "model_type": args.model_type,
                "visual_architecture": args.visual_architecture,
                "joint_actions": joint_actions,
                "action_space": args.action_space,
                "num_actions": num_actions,
                "num_scales": len(SCALE_MULTIPLIERS)
                if args.action_space == "factorized"
                else 0,
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size_per_gpu": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "world_size": world_size,
                "optimizer": "AdamW",
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "precision": precision,
                "gradient_clip_norm": 1.0,
                "num_workers_per_rank": args.num_workers,
                "input_sha256": input_sha256,
                "train_states": args.train_states,
                "draft_state_policy": args.draft_state_policy,
                "label_mode": args.label_mode,
                "class_weight_power": args.class_weight_power,
                "class_counts": class_counts.tolist(),
                "core_pooling": args.core_pooling,
                "use_outside": not args.no_outside,
                "shared_heads": args.shared_heads,
                "use_geometry": args.geometry_fusion,
                "contrast_only": args.contrast_only,
                "causal_action_only": args.causal_action_only,
                "ordered_evidence_only": args.ordered_evidence_only,
                "ordered_vector_evidence": args.ordered_vector_evidence,
                "transition_loss_weight": args.transition_loss_weight,
                "transition_target": args.transition_target,
                "saliency_positive_weight_cap": (
                    args.saliency_positive_weight_cap
                ),
                "objective": args.objective,
                "utility_temperature": args.utility_temperature,
                "min_gain_to_move": args.min_gain_to_move,
                "refineability": args.objective in (
                    "refineability", "causal_refineability"
                ),
                "causal_refineability": (
                    args.objective == "causal_refineability"
                ),
                "causal_refineability_version": (
                    2 if args.objective == "causal_refineability" else 1
                ),
                "action_threshold": args.action_threshold,
                "init_checkpoint_sha256": init_checkpoint_sha256,
                "shuffled_keep_ratio": args.shuffled_keep_ratio,
                "shuffled_keep_seed": args.shuffled_keep_seed,
                "causal_mismatch_ratio": args.causal_mismatch_ratio,
            },
            checkpoint_path,
        )
        checkpoint_sha256 = hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest()
        threshold = best["threshold"]
        action_diagnostics = (
            side_value_diagnostics(
                dev,
                _utility_values(dev_logits, args.utility_temperature, args.action_space)
                if args.objective == "utility_distribution" else dev_logits,
                threshold,
                args.action_space,
                args.min_gain_to_move,
            )
            if args.objective in ("value", "utility_distribution")
            else side_action_diagnostics(
                dev,
                dev_logits,
                threshold,
                args.action_space,
                args.min_gain_to_move,
            )
            if not joint_actions
            and args.objective in (
                "classification", "value", "utility_distribution"
            )
            else None
        )
        best["action_diagnostics"] = action_diagnostics
        (output / "dev_threshold_search.json").write_text(
            json.dumps(candidates, indent=2) + "\n"
        )
        pilot_result = None
        if args.pilot_baseline:
            master = dict(master)
            pilot_source = json.loads(Path(args.pilot_baseline).read_text(encoding="utf-8-sig"))
            for row in pilot_source:
                targets = canonical_spans(row["span"])
                master[row["source_id"]] = {
                    "query": row["query"],
                    "gt_span": targets[0],
                    "gt_spans": targets,
                }
            pilot = prediction_rows(args.pilot_baseline, master)
            pilot_logits = infer(
                bare_model, pilot, cache, device, args.eval_batch_size
            )
            if args.objective == "value":
                pilot_result = evaluate_value(
                    pilot, pilot_logits, threshold, args.action_space
                )
            elif args.objective == "utility_distribution":
                pilot_result = evaluate_utility_distribution(
                    pilot,
                    pilot_logits,
                    threshold,
                    args.utility_temperature,
                    args.action_space,
                )
            elif args.objective in ("refineability", "causal_refineability"):
                pilot_result = evaluate_refineability(
                    pilot,
                    pilot_logits,
                    threshold,
                    args.action_threshold,
                    args.action_space,
                )
            elif joint_actions:
                pilot_result = evaluate_joint(
                    pilot, pilot_logits, threshold
                )
            else:
                pilot_result = evaluate(
                    pilot,
                    pilot_logits,
                    threshold,
                    args.action_space,
                    args.min_gain_to_move,
                )
            (output / "pilot300_result.json").write_text(
                json.dumps(pilot_result, indent=2) + "\n"
            )
        summary = {
            **metadata,
            "protocol": (
                "eventbridge_ecr_paired_ce_v1" if paired else
                "qwen3_c2b_ordered_utility_distribution_v30"
                if args.objective == "utility_distribution"
                else "qwen3_qv_saliency_ordered_vector_utility_v3"
                if args.objective == "value"
                and args.transition_target == "qv_saliency"
                else "qwen3_c2b_candidate_delta_iou_regression_v1"
                if args.objective == "value"
                else (
                    "qwen3_c2b_causal_preservation_gate_v1"
                    if args.objective == "causal_refineability"
                    else "qwen3_c2b_frozen_action_refineability_v1"
                    if args.objective == "refineability"
                    else (
                        "qwen3_qv_saliency_ordered_vector_transition_v1"
                        if args.transition_target == "qv_saliency"
                        else "qwen3_c2b_ordered_transition_v3"
                        if args.ordered_evidence_only
                        else "qwen3_c2b_ordered_vector_transition_v4"
                        if args.ordered_vector_evidence
                        else "qwen3_c2b_causal_action_single_ce_v1"
                        if args.causal_action_only
                        else "qwen3_c2b_joint9_single_ce_v1"
                        if joint_actions
                        else (
                            "qwen3_c2b_oracle_action_factorized_v3"
                            if args.action_space == "factorized"
                            else "qwen3_c2b_oracle_action_single_ce_v2"
                        )
                    )
                )
            ),
            "model_type": args.model_type,
            "visual_architecture": args.visual_architecture,
            "joint_actions": joint_actions,
            "checkpoint_sha256": checkpoint_sha256,
            "input_dim": args.input_dim,
            "backbone_label": args.backbone_label,
            "parameters": sum(
                parameter.numel() for parameter in bare_model.parameters()
            ),
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in bare_model.parameters()
                if parameter.requires_grad
            ),
            "epochs": args.epochs,
            "seed": args.seed,
            "batch_size_per_gpu": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "world_size": world_size,
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "precision": precision,
            "gradient_clip_norm": 1.0,
            "num_workers_per_rank": args.num_workers,
            "input_sha256": input_sha256,
            "hidden_dim": args.hidden_dim,
            "action_space": args.action_space,
            "label_mode": args.label_mode,
            "class_weight_power": args.class_weight_power,
            "class_counts": class_counts.tolist(),
            "core_pooling": args.core_pooling,
            "use_outside": not args.no_outside,
            "shared_heads": args.shared_heads,
            "use_geometry": args.geometry_fusion,
            "contrast_only": args.contrast_only,
            "causal_action_only": args.causal_action_only,
            "ordered_evidence_only": args.ordered_evidence_only,
            "ordered_vector_evidence": args.ordered_vector_evidence,
            "transition_loss_weight": args.transition_loss_weight,
            "transition_target": args.transition_target,
            "saliency_positive_weight_cap": args.saliency_positive_weight_cap,
            "objective": args.objective,
            "utility_temperature": args.utility_temperature,
            "init_checkpoint_sha256": init_checkpoint_sha256,
            "min_gain_to_move": args.min_gain_to_move,
            "action_threshold": args.action_threshold,
            "causal_mismatch_ratio": args.causal_mismatch_ratio,
            "shuffled_keep_ratio": args.shuffled_keep_ratio,
            "shuffled_keep_seed": args.shuffled_keep_seed,
            "counterfactual_examples_seen_rank0": counterfactual_examples_seen,
            "train_pairs": len(dataset),
            "train_states": args.train_states,
            "draft_state_policy": args.draft_state_policy,
            "dev_queries": len(dev),
            "pilot_queries": len(pilot_result["predictions"])
            if pilot_result
            else 0,
            "selected_threshold": threshold,
            "threshold_selection": args.threshold_selection,
            "dev": {key: value for key, value in best.items() if key != "predictions"},
            "dev_action_diagnostics": action_diagnostics,
            "pilot": {
                key: value
                for key, value in pilot_result.items()
                if key != "predictions"
            }
            if pilot_result
            else None,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("QWEN3_C2B_TRAINING_COMPLETE")
        print(json.dumps(summary, indent=2), flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
