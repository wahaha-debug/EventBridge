#!/usr/bin/env python3
"""Evaluate a frozen Core2Boundary checkpoint with multi-window ground truth."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

JOINT_TRAIN_PROTOCOL = "qwen3_qv_joint_lora_c2b_train_v1"
JOINT_TRAIN_PROTOCOLS = {
    JOINT_TRAIN_PROTOCOL,
    "qwen3_charades_joint_lora_c2b_train_v1",
    "qwen3_activitynet_joint_lora_c2b_train_v1",
    "qwen3_qv_joint_state_curriculum_train_v2_1",
    "qwen3_charades_joint_state_curriculum_train_v2_1",
    "qwen3_activitynet_joint_state_curriculum_train_v2_1",
}
JOINT_EVAL_PROTOCOL = "qwen3_c2b_joint_multigt_official_eval_v1"
JOINT_DRAFT_STATE_POLICIES = {
    "qwen3_qv_joint_state_curriculum_train_v2_1": (
        "proposal_aligned_dynamic_valid_neighbor_1to1_loss_mass"
    ),
    "qwen3_charades_joint_state_curriculum_train_v2_1": (
        "proposal_aligned_dynamic_valid_neighbor_1to1_loss_mass"
    ),
    "qwen3_activitynet_joint_state_curriculum_train_v2_1": (
        "proposal_aligned_dynamic_valid_neighbor_1to1_loss_mass"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def reserve_output(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"refusing to overwrite frozen official result: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def atomic_json(path, value):
    path = Path(path)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def valid_span(value, duration=None):
    if not isinstance(value, list) or len(value) != 2:
        return False
    if not all(
        isinstance(item, (int, float)) and math.isfinite(item)
        for item in value
    ):
        return False
    start, end = map(float, value)
    if not 0.0 <= start < end:
        return False
    return duration is None or end <= float(duration)


def canonical_prediction(value, duration):
    if not isinstance(value, list) or len(value) != 2:
        return None
    if not all(
        isinstance(item, (int, float)) and math.isfinite(item)
        for item in value
    ):
        return None
    start, end = map(float, value)
    if start >= end:
        return None
    duration = float(duration)
    clipped = [
        min(max(start, 0.0), duration),
        min(max(end, 0.0), duration),
    ]
    return clipped if valid_span(clipped, duration) else None


def canonical_spans(value):
    if valid_span(value):
        return [list(map(float, value))]
    if not isinstance(value, list) or not value:
        raise ValueError(f"invalid multi-window target: {value}")
    spans = [list(map(float, span)) for span in value if valid_span(span)]
    if len(spans) != len(value):
        raise ValueError(f"invalid multi-window target: {value}")
    return spans


def segment_iou(prediction, target):
    if not valid_span(prediction) or not valid_span(target):
        return 0.0
    intersection = max(
        0.0,
        min(prediction[1], target[1])
        - max(prediction[0], target[0]),
    )
    union = max(prediction[1], target[1]) - min(
        prediction[0], target[0]
    )
    return intersection / union if union > 0 else 0.0


def maximum_iou(prediction, targets):
    return max(segment_iou(prediction, target) for target in targets)


def metrics(values):
    return {
        "mIoU": 100.0 * sum(values) / len(values),
        **{
            f"R@{threshold:.1f}": (
                100.0
                * sum(value >= threshold for value in values)
                / len(values)
            )
            for threshold in (0.3, 0.5, 0.7)
        },
    }


def video_cluster_bootstrap(predictions, samples, seed):
    clusters = defaultdict(list)
    for row in predictions:
        delta = maximum_iou(row["pred"], row["gt_spans"]) - maximum_iou(
            row["draft"], row["gt_spans"]
        )
        clusters[row["video_id"]].append(delta)
    video_ids = sorted(clusters)
    generator = random.Random(seed)
    draws = []
    for _ in range(samples):
        sampled = [
            video_ids[generator.randrange(len(video_ids))]
            for _ in video_ids
        ]
        values = [delta for video_id in sampled for delta in clusters[video_id]]
        draws.append(100.0 * sum(values) / len(values))
    draws.sort()
    return {
        "unit": "video",
        "video_clusters": len(video_ids),
        "samples": samples,
        "seed": seed,
        "delta_mIoU_95_ci": [
            draws[int(0.025 * samples)],
            draws[int(0.975 * samples) - 1],
        ],
        "fraction_delta_le_zero": (
            sum(value <= 0 for value in draws) / samples
        ),
    }


def normalized_checkpoint(checkpoint):
    """Complete metadata omitted by the joint trainer, with shape checks."""
    if checkpoint.get("protocol") not in JOINT_TRAIN_PROTOCOLS:
        return checkpoint
    expected_draft_policy = JOINT_DRAFT_STATE_POLICIES.get(
        checkpoint["protocol"], "neighborhood"
    )
    for key, expected in (
        ("visual_architecture", "token_interaction_canonical"),
        ("train_states", 9),
        ("draft_state_policy", expected_draft_policy),
    ):
        if checkpoint.get(key) != expected:
            raise ValueError(f"joint checkpoint {key} drift")
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("joint checkpoint state_dict is missing")
    core_pooling = checkpoint.get("core_pooling", "attention")
    use_outside = checkpoint.get("use_outside", True)
    shared_heads = checkpoint.get("shared_heads", False)
    canonical_boundaries = checkpoint.get("canonical_boundaries", True)
    shared_transition = checkpoint.get("shared_transition", True)
    if core_pooling not in ("attention", "mean"):
        raise ValueError("joint checkpoint core_pooling drift")
    for name, value in (
        ("use_outside", use_outside),
        ("shared_heads", shared_heads),
        ("canonical_boundaries", canonical_boundaries),
        ("shared_transition", shared_transition),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"joint checkpoint {name} drift")
    expected_shapes = {
        "visual_projection.1.weight": (512, 4096),
        "query_projection.1.weight": (512, 4096),
        "left_head.4.weight": (3, 512),
    }
    if not shared_heads:
        expected_shapes["right_head.4.weight"] = (3, 512)
    for key, expected in expected_shapes.items():
        value = state.get(key)
        if value is None or tuple(value.shape) != expected:
            raise ValueError(
                f"joint checkpoint tensor shape drift: {key}"
            )
    return {
        **checkpoint,
        "hidden_dim": 512,
        "model_type": "visual",
        "action_space": "direction3",
        "objective": "classification",
        "class_weight_power": 1.0,
        "core_pooling": core_pooling,
        "use_outside": use_outside,
        "shared_heads": shared_heads,
        "canonical_boundaries": canonical_boundaries,
        "shared_transition": shared_transition,
        "joint_actions": False,
    }


def build_model(checkpoint):
    from qwen3_c2b_model import (
        Core2Boundary,
        MetadataBoundary,
        TokenInteractionCore2Boundary,
        action_space_spec,
    )

    model_type = checkpoint.get("model_type", "visual")
    action_space = checkpoint.get("action_space", "direction3")
    num_actions, _ = action_space_spec(action_space)
    if model_type == "visual":
        architecture = checkpoint.get("visual_architecture", "pooled")
        if architecture.startswith("token_interaction"):
            model = TokenInteractionCore2Boundary(
                input_dim=checkpoint.get("input_dim", 4096),
                hidden_dim=checkpoint["hidden_dim"],
                num_actions=num_actions,
                core_pooling=checkpoint.get("core_pooling", "attention"),
                use_outside=checkpoint.get("use_outside", True),
                shared_heads=checkpoint.get("shared_heads", False),
                canonical_boundaries=(
                    architecture == "token_interaction_canonical"
                ),
                shared_transition=(
                    architecture == "token_interaction_canonical"
                ),
                phase_core=(
                    architecture == "token_interaction_phase"
                ),
                joint_actions=checkpoint.get("joint_actions", False),
                contrast_only=checkpoint.get("contrast_only", False),
                ordered_evidence_only=checkpoint.get(
                    "ordered_evidence_only", False
                ),
                ordered_vector_evidence=checkpoint.get(
                    "ordered_vector_evidence", False
                ),
            )
        else:
            model = Core2Boundary(
                input_dim=checkpoint.get("input_dim", 4096),
                hidden_dim=checkpoint["hidden_dim"],
                num_actions=num_actions,
                factorized=action_space == "factorized",
                core_pooling=checkpoint.get("core_pooling", "attention"),
                use_outside=checkpoint.get("use_outside", True),
                shared_heads=checkpoint.get("shared_heads", False),
                refineability=checkpoint.get("refineability", False),
                causal_action_only=checkpoint.get("causal_action_only", False),
                use_geometry=checkpoint.get("use_geometry", False),
            )
    else:
        model = MetadataBoundary(
            hidden_dim=checkpoint["hidden_dim"],
            num_actions=num_actions,
            factorized=action_space == "factorized",
            joint_actions=checkpoint.get("joint_actions", False),
        )
    model.load_state_dict(checkpoint["state_dict"])
    return model, model_type, action_space


def evaluate(
    rows,
    invalid_rows,
    logits,
    threshold,
    action_space,
    joint_actions=False,
):
    from qwen3_c2b_model import (
        action_space_spec,
        apply_boundary_actions,
    )

    _, keep_action = action_space_spec(action_space)
    base_ious = []
    refined_ious = []
    predictions = []
    changed = helped = hurt = 0
    endpoint_changes = defaultdict(int)
    for row in rows:
        values = logits[row["source_id"]]
        if joint_actions:
            joint_probability = values[0].softmax(-1)
            joint_action = int(joint_probability.argmax())
            joint_confidence = float(joint_probability[joint_action])
            if joint_confidence < threshold:
                joint_action = 4
            left_action, right_action = divmod(joint_action, 3)
            left_probability = right_probability = None
        else:
            left, right = values[:2]
            left_probability = left.softmax(-1)
            right_probability = right.softmax(-1)
            left_action = int(left_probability.argmax())
            right_action = int(right_probability.argmax())
            if float(left_probability[left_action]) < threshold:
                left_action = keep_action
            if float(right_probability[right_action]) < threshold:
                right_action = keep_action
        left_scale = right_scale = 1
        if action_space == "factorized" and not joint_actions:
            left_scale = int(values[2].argmax())
            right_scale = int(values[3].argmax())
        refined = apply_boundary_actions(
            row["draft"],
            left_action,
            right_action,
            row["duration"],
            action_space,
            left_scale,
            right_scale,
        )
        base_iou = maximum_iou(row["draft"], row["gt_spans"])
        refined_iou = maximum_iou(refined, row["gt_spans"])
        is_changed = refined != row["draft"]
        changed += is_changed
        helped += is_changed and refined_iou > base_iou + 1e-9
        hurt += is_changed and refined_iou + 1e-9 < base_iou
        left_changed = refined[0] != row["draft"][0]
        right_changed = refined[1] != row["draft"][1]
        key = (
            "both"
            if left_changed and right_changed
            else "left_only"
            if left_changed
            else "right_only"
            if right_changed
            else "none"
        )
        endpoint_changes[key] += 1
        base_ious.append(base_iou)
        refined_ious.append(refined_iou)
        prediction = {
            **row,
            "pred": refined,
            "left_action": left_action,
            "right_action": right_action,
            "left_scale": left_scale,
            "right_scale": right_scale,
        }
        if joint_actions:
            prediction.update(
                {
                    "joint_action": joint_action,
                    "joint_confidence": joint_confidence,
                }
            )
        else:
            prediction.update(
                {
                    "left_confidence": float(left_probability.max()),
                    "right_confidence": float(right_probability.max()),
                }
            )
        predictions.append(prediction)

    for row in invalid_rows:
        base_ious.append(0.0)
        refined_ious.append(0.0)
        endpoint_changes["none"] += 1
        predictions.append({**row, "pred": row["draft"]})

    base = metrics(base_ious)
    ours = metrics(refined_ious)
    return {
        "threshold": threshold,
        "base": base,
        "ours": ours,
        "delta": {key: ours[key] - base[key] for key in base},
        "changed": changed,
        "helped": helped,
        "hurt": hurt,
        "helped_over_hurt": helped / max(hurt, 1),
        "hurt_over_changed": hurt / max(changed, 1),
        "endpoint_changes": dict(endpoint_changes),
        "predictions": predictions,
    }


def evaluate_value(rows, invalid_rows, values, threshold, action_space):
    from qwen3_c2b_model import action_space_spec, apply_boundary_actions

    _, keep_action = action_space_spec(action_space)
    base_ious = []
    refined_ious = []
    predictions = []
    changed = helped = hurt = 0
    endpoint_changes = defaultdict(int)
    for row in rows:
        left_values, right_values = values[row["source_id"]][:2]
        actions = []
        gains = []
        for side_values in (left_values, right_values):
            action = int(side_values.argmax())
            gain = float(side_values[action])
            if gain <= threshold:
                action = keep_action
            actions.append(action)
            gains.append(gain)
        refined = apply_boundary_actions(
            row["draft"], actions[0], actions[1], row["duration"], action_space
        )
        base_iou = maximum_iou(row["draft"], row["gt_spans"])
        refined_iou = maximum_iou(refined, row["gt_spans"])
        is_changed = refined != row["draft"]
        changed += is_changed
        helped += is_changed and refined_iou > base_iou + 1e-9
        hurt += is_changed and refined_iou + 1e-9 < base_iou
        left_changed = refined[0] != row["draft"][0]
        right_changed = refined[1] != row["draft"][1]
        endpoint_changes[
            "both" if left_changed and right_changed else
            "left_only" if left_changed else
            "right_only" if right_changed else "none"
        ] += 1
        base_ious.append(base_iou)
        refined_ious.append(refined_iou)
        predictions.append(
            {
                **row,
                "pred": refined,
                "left_action": actions[0],
                "right_action": actions[1],
                "left_predicted_gain": gains[0],
                "right_predicted_gain": gains[1],
            }
        )
    for row in invalid_rows:
        base_ious.append(0.0)
        refined_ious.append(0.0)
        endpoint_changes["none"] += 1
        predictions.append({**row, "pred": row["draft"]})
    base = metrics(base_ious)
    ours = metrics(refined_ious)
    return {
        "threshold": threshold,
        "base": base,
        "ours": ours,
        "delta": {key: ours[key] - base[key] for key in base},
        "changed": changed,
        "helped": helped,
        "hurt": hurt,
        "helped_over_hurt": helped / max(hurt, 1),
        "hurt_over_changed": hurt / max(changed, 1),
        "endpoint_changes": dict(endpoint_changes),
        "predictions": predictions,
    }


def main():
    import torch

    from train_qwen3_c2b import infer, load_cache

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--official-input-audit")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--evaluation-split-label",
        choices=("official", "confirmation"),
        default="official",
        help="Mark a fresh train-derived confirmation evaluation explicitly.",
    )
    args = parser.parse_args()
    output = reserve_output(args.output)

    baseline_path = Path(args.baseline)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    rows = []
    invalid_rows = []
    clipped_base_queries = 0
    for item in baseline:
        duration = float(item["duration"])
        raw_prediction = item.get("pred")
        prediction = canonical_prediction(raw_prediction, duration)
        common = {
            "source_id": item["source_id"],
            "video_id": item["video_id"],
            "query": item["query"],
            "gt_spans": canonical_spans(item["span"]),
            "duration": duration,
        }
        if prediction is not None:
            raw_prediction = list(map(float, raw_prediction))
            was_clipped = prediction != raw_prediction
            clipped_base_queries += was_clipped
            rows.append(
                {
                    **common,
                    "draft": prediction,
                    "draft_raw": raw_prediction,
                    "base_was_clipped": was_clipped,
                }
            )
        else:
            invalid_rows.append(
                {
                    **common,
                    "draft": item.get("pred"),
                    "skipped_invalid_base": True,
                }
            )
    if len(baseline) != len(rows) + len(invalid_rows):
        raise AssertionError("baseline accounting mismatch")
    if len(baseline) != len({row["source_id"] for row in baseline}):
        raise ValueError("duplicate source_id")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = normalized_checkpoint(torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    ))
    objective = checkpoint.get("objective", "classification")
    if objective not in ("classification", "value"):
        raise ValueError("multi-GT evaluator supports classification/value checkpoints")
    model, model_type, action_space = build_model(checkpoint)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    model = model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    cache = load_cache(args.cache)
    logits = infer(model, rows, cache, device, args.batch_size)
    result = (
        evaluate_value(
            rows, invalid_rows, logits, args.threshold, action_space
        )
        if objective == "value"
        else evaluate(
            rows,
            invalid_rows,
            logits,
            args.threshold,
            action_space,
            checkpoint.get("joint_actions", False),
        )
    )
    if (
        args.evaluation_split_label == "confirmation"
        and not checkpoint.get("joint_actions", False)
    ):
        from train_qwen3_c2b import (
            side_action_diagnostics,
            side_value_diagnostics,
        )

        diagnostic = (
            side_value_diagnostics
            if objective == "value"
            else side_action_diagnostics
        )
        result["action_diagnostics"] = diagnostic(
            rows, logits, args.threshold, action_space,
            checkpoint.get("min_gain_to_move", 0.0)
        )
    order = {row["source_id"]: index for index, row in enumerate(baseline)}
    result["predictions"].sort(key=lambda row: order[row["source_id"]])
    result["video_cluster_bootstrap"] = video_cluster_bootstrap(
        result["predictions"], args.bootstrap_samples, args.seed
    )
    result.update(
        {
            "protocol": (
                "qwen3_c2b_frozen_multigt_confirmation_eval_v1"
                if args.evaluation_split_label == "confirmation"
                else JOINT_EVAL_PROTOCOL
                if checkpoint.get("protocol") in JOINT_TRAIN_PROTOCOLS
                else "qwen3_c2b_frozen_multigt_official_eval_v2"
            ),
            "evaluation_split_label": args.evaluation_split_label,
            "checkpoint_train_protocol": checkpoint.get("protocol"),
            "multi_gt_rule": "maximum IoU over all relevant_windows",
            "base_clipping_rule": (
                "clip finite predictions to [0,duration] before Base and Ours"
            ),
            "row_filtering": False,
            "total_queries": len(baseline),
            "valid_base_queries": len(rows),
            "invalid_base_queries": len(invalid_rows),
            "clipped_base_queries": clipped_base_queries,
            "model_type": model_type,
            "visual_architecture": checkpoint.get(
                "visual_architecture", "pooled"
            ),
            "action_space": action_space,
            "objective": objective,
            "train_states": checkpoint.get("train_states", 1),
            "draft_state_policy": checkpoint.get(
                "draft_state_policy", "neighborhood"
            ),
            "class_weight_power": checkpoint.get(
                "class_weight_power", 0.0
            ),
            "core_pooling": checkpoint.get("core_pooling", "attention"),
            "use_outside": checkpoint.get("use_outside", True),
            "shared_heads": checkpoint.get("shared_heads", False),
            "use_geometry": checkpoint.get("use_geometry", False),
            "baseline_sha256": sha256(baseline_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "official_input_audit_sha256": (
                sha256(Path(args.official_input_audit))
                if args.official_input_audit
                else None
            ),
        }
    )
    atomic_json(output, result)
    summary = {key: value for key, value in result.items() if key != "predictions"}
    print("QWEN3_C2B_MULTIGT_FROZEN_EVAL_PASS")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
