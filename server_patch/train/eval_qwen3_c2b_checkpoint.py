#!/usr/bin/env python3
"""Evaluate a frozen Core2Boundary checkpoint on a frozen Qwen3 baseline."""

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen3_c2b_model import (
    Core2Boundary,
    MetadataBoundary,
    TokenInteractionCore2Boundary,
    action_space_spec,
)
from train_qwen3_c2b import (
    evaluate,
    evaluate_joint,
    evaluate_refineability,
    evaluate_utility_distribution,
    evaluate_value,
    infer,
    infer_cache_input_dim,
    load_cache,
    query_cache_features,
)


def canonical_span(value):
    if len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    assert len(value) == 2
    return list(map(float, value))


def valid_span(value, duration=None):
    if (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], list)
    ):
        value = value[0]
    if not isinstance(value, list) or len(value) != 2:
        return False
    if not all(isinstance(item, (int, float)) and math.isfinite(item) for item in value):
        return False
    start, end = map(float, value)
    return (
        0.0 <= start < end
        and (duration is None or end <= float(duration) + 1e-6)
    )


def bootstrap_delta(rows, samples, seed):
    def iou(prediction, target):
        if not valid_span(prediction):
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

    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")

    deltas_by_video = defaultdict(list)
    for row in rows:
        deltas_by_video[row["video_id"]].append(
            iou(row["pred"], row["gt"])
            - iou(row["draft"], row["gt"])
        )
    if not deltas_by_video:
        raise ValueError("bootstrap requires at least one prediction row")

    video_ids = sorted(deltas_by_video)
    generator = random.Random(seed)
    values = []
    for _ in range(samples):
        sampled = [
            video_ids[generator.randrange(len(video_ids))]
            for _ in video_ids
        ]
        total_delta = sum(
            sum(deltas_by_video[video_id]) for video_id in sampled
        )
        total_queries = sum(
            len(deltas_by_video[video_id]) for video_id in sampled
        )
        values.append(100.0 * total_delta / total_queries)
    values.sort()
    low = values[int(0.025 * samples)]
    high = values[max(0, int(0.975 * samples) - 1)]
    return {
        "samples": samples,
        "seed": seed,
        "unit": "video",
        "video_count": len(video_ids),
        "delta_mIoU_95_ci": [low, high],
        "fraction_delta_le_zero": sum(value <= 0 for value in values)
        / samples,
    }


def scale_metrics(metrics, valid_count, total_count):
    factor = valid_count / total_count
    return {key: value * factor for key, value in metrics.items()}


def cross_video_donors(rows):
    """Return a deterministic row-level derangement across video IDs."""
    by_video = defaultdict(list)
    for row in sorted(rows, key=lambda item: (item["video_id"], item["source_id"])):
        by_video[row["video_id"]].append(row)
    video_ids = sorted(by_video)
    if len(video_ids) < 2:
        raise ValueError("cross-video intervention requires at least two videos")
    donors = {}
    for index, video_id in enumerate(video_ids):
        donor_rows = by_video[video_ids[(index + 1) % len(video_ids)]]
        for row_index, row in enumerate(by_video[video_id]):
            donor = donor_rows[row_index % len(donor_rows)]
            if donor["video_id"] == row["video_id"]:
                raise AssertionError("intervention donor must be cross-video")
            donors[row["source_id"]] = donor
    if len(donors) != len(rows):
        raise AssertionError("intervention donor coverage mismatch")
    return donors


def cache_frame_count(cache, row):
    frames, _, _ = query_cache_features(
        cache[row["video_id"]], row["source_id"]
    )
    count = int(len(frames))
    if count <= 0:
        raise ValueError(f"empty frame cache: {row['source_id']}")
    return count


def matched_cross_video_donors(rows, cache, donor_seed=0, pool_size=1):
    """Match seeded cross-video donors in log duration/frame-count space."""
    if pool_size < 1:
        raise ValueError("matched donor pool size must be positive")
    ordered = sorted(rows, key=lambda item: (item["video_id"], item["source_id"]))
    frame_counts = {
        row["source_id"]: cache_frame_count(cache, row) for row in ordered
    }
    video_ids = sorted({row["video_id"] for row in ordered})
    video_codes = {video_id: index for index, video_id in enumerate(video_ids)}
    codes = torch.tensor(
        [video_codes[row["video_id"]] for row in ordered], dtype=torch.long
    )
    features = torch.tensor(
        [
            [
                math.log(float(row["duration"])),
                math.log(frame_counts[row["source_id"]]),
            ]
            for row in ordered
        ],
        dtype=torch.float64,
    )
    distances = torch.cdist(features, features)
    distances.masked_fill_(codes[:, None] == codes[None, :], math.inf)
    available = torch.isfinite(distances).sum(dim=1)
    if int(available.min()) < pool_size:
        raise ValueError(
            "matched intervention has fewer cross-video candidates than "
            f"pool size: {int(available.min())} < {pool_size}"
        )
    nearest_indices = torch.topk(
        distances, k=pool_size, dim=1, largest=False, sorted=True
    ).indices.tolist()
    donors = {}
    diagnostics = []
    for source_index, source in enumerate(ordered):
        source_duration = float(source["duration"])
        source_frames = frame_counts[source["source_id"]]
        nearest = [ordered[index] for index in nearest_indices[source_index]]
        start_rank = int.from_bytes(
            hashlib.sha256(
                (
                    "c2b-matched-donor-multimap-v1:"
                    f"{source['source_id']}"
                ).encode()
            ).digest()[:8],
            "big",
        )
        selected_rank = (start_rank + donor_seed) % len(nearest)
        donor = nearest[selected_rank]
        duration_log_ratio = abs(
            math.log(float(donor["duration"]) / source_duration)
        )
        frame_log_ratio = abs(
            math.log(frame_counts[donor["source_id"]] / source_frames)
        )
        donors[source["source_id"]] = donor
        diagnostics.append(
            {
                "source_id": source["source_id"],
                "donor_source_id": donor["source_id"],
                "donor_seed": donor_seed,
                "candidate_pool_size": pool_size,
                "selected_rank": selected_rank,
                "duration_log_ratio": duration_log_ratio,
                "frame_count_log_ratio": frame_log_ratio,
                "joint_log_distance": math.hypot(
                    duration_log_ratio, frame_log_ratio
                ),
            }
        )
    if len(donors) != len(rows):
        raise AssertionError("matched donor coverage mismatch")
    return donors, diagnostics


def donor_distance_summary(diagnostics):
    if not diagnostics:
        return None

    def quantile(values, fraction):
        ordered = sorted(values)
        return ordered[round((len(ordered) - 1) * fraction)]

    output = {"queries": len(diagnostics)}
    for key in (
        "duration_log_ratio",
        "frame_count_log_ratio",
        "joint_log_distance",
    ):
        values = [row[key] for row in diagnostics]
        output[key] = {
            "median": quantile(values, 0.5),
            "p95": quantile(values, 0.95),
            "max": max(values),
        }
    return output


def apply_intervention(
    rows,
    intervention,
    cache=None,
    matched_donor_seed=0,
    matched_donor_pool_size=1,
):
    if intervention in ("none", "inside_outside_swap", "head_bias_only"):
        return rows, None, None
    if intervention == "video_feature_matched_shuffle":
        if cache is None:
            raise ValueError("matched donor intervention requires cache")
        donors, diagnostics = matched_cross_video_donors(
            rows,
            cache,
            donor_seed=matched_donor_seed,
            pool_size=matched_donor_pool_size,
        )
    else:
        donors = cross_video_donors(rows)
        diagnostics = None
    output = []
    for row in rows:
        donor = donors[row["source_id"]]
        updated = dict(row)
        if intervention == "query_shuffle":
            updated["intervention_query_video_id"] = donor["video_id"]
            updated["intervention_query_source_id"] = donor["source_id"]
        elif intervention in (
            "video_feature_shuffle",
            "video_feature_matched_shuffle",
        ):
            updated["intervention_feature_video_id"] = donor["video_id"]
            updated["intervention_feature_source_id"] = donor["source_id"]
        else:
            raise ValueError(f"unknown intervention: {intervention}")
        output.append(updated)
    return output, donors, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--matched-donor-seed", type=int, default=0)
    parser.add_argument("--matched-donor-pool-size", type=int, default=1)
    parser.add_argument(
        "--include-logits",
        action="store_true",
        help="Store per-query left/right raw action logits for offline audits.",
    )
    parser.add_argument(
        "--intervention",
        choices=(
            "none",
            "query_shuffle",
            "video_feature_shuffle",
            "video_feature_matched_shuffle",
            "inside_outside_swap",
            "head_bias_only",
        ),
        default="none",
    )
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    rows = []
    invalid_rows = []
    for row in baseline:
        duration = float(row["duration"])
        common = {
            "source_id": row["source_id"],
            "video_id": row["video_id"],
            "query": row["query"],
            "gt": canonical_span(row["span"]),
            "duration": duration,
        }
        if valid_span(row.get("pred"), duration):
            rows.append(
                {**common, "draft": canonical_span(row["pred"])}
            )
        else:
            invalid_rows.append(
                {
                    **common,
                    "draft": row.get("pred"),
                    "pred": row.get("pred"),
                    "skipped_invalid_base": True,
                }
            )
    assert len(baseline) == len(rows) + len(invalid_rows)
    assert len(baseline) == len({row["source_id"] for row in baseline})

    cache = load_cache(args.cache)
    rows, intervention_donors, donor_diagnostics = apply_intervention(
        rows,
        args.intervention,
        cache,
        matched_donor_seed=args.matched_donor_seed,
        matched_donor_pool_size=args.matched_donor_pool_size,
    )
    cache_input_dim = infer_cache_input_dim(cache)
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    model_type = checkpoint.get("model_type", "visual")
    input_dim = int(checkpoint.get("input_dim", 4096))
    if input_dim != cache_input_dim:
        raise ValueError(
            f"checkpoint/cache input dimension mismatch: "
            f"{input_dim} != {cache_input_dim}"
        )
    action_space = checkpoint.get("action_space", "direction3")
    num_actions, _ = action_space_spec(action_space)
    if model_type == "visual":
        architecture = checkpoint.get("visual_architecture", "pooled")
        if architecture.startswith("token_interaction"):
            model = TokenInteractionCore2Boundary(
                input_dim=input_dim,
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
                input_dim=input_dim,
                hidden_dim=checkpoint["hidden_dim"],
                num_actions=num_actions,
                factorized=action_space == "factorized",
                core_pooling=checkpoint.get("core_pooling", "attention"),
                use_outside=checkpoint.get("use_outside", True),
                shared_heads=checkpoint.get("shared_heads", False),
                refineability=checkpoint.get("refineability", False),
                causal_refineability=checkpoint.get(
                    "causal_refineability", False
                ),
                causal_refineability_version=checkpoint.get(
                    "causal_refineability_version", 1
                ),
                causal_action_only=checkpoint.get(
                    "causal_action_only", False
                ),
                use_geometry=checkpoint.get("use_geometry", False),
            )
    else:
        model = MetadataBoundary(
            hidden_dim=checkpoint["hidden_dim"],
            num_actions=num_actions,
            factorized=action_space == "factorized",
            joint_actions=checkpoint.get("joint_actions", False),
        )
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    model.load_state_dict(checkpoint["state_dict"])
    if args.intervention in ("inside_outside_swap", "head_bias_only"):
        if not isinstance(model, Core2Boundary):
            raise ValueError("feature intervention requires pooled Core2Boundary")
        model.intervention = args.intervention
    model = model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    logits = infer(model, rows, cache, device, args.batch_size)
    objective = checkpoint.get("objective", "classification")
    if objective == "value":
        result = evaluate_value(rows, logits, args.threshold, action_space)
    elif objective == "utility_distribution":
        result = evaluate_utility_distribution(
            rows,
            logits,
            args.threshold,
            checkpoint["utility_temperature"],
            action_space,
        )
    elif objective in ("refineability", "causal_refineability"):
        result = evaluate_refineability(
            rows,
            logits,
            args.threshold,
            checkpoint["action_threshold"],
            action_space,
        )
    elif checkpoint.get("joint_actions", False):
        result = evaluate_joint(rows, logits, args.threshold)
    else:
        result = evaluate(rows, logits, args.threshold, action_space)
    valid_predictions = result["predictions"]
    if args.include_logits:
        for row in valid_predictions:
            raw = logits[row["source_id"]]
            row["left_raw_logits"] = [float(value) for value in raw[0]]
            row["right_raw_logits"] = [float(value) for value in raw[1]]
    all_predictions = {
        row["source_id"]: row
        for row in valid_predictions + invalid_rows
    }
    result["predictions"] = [
        all_predictions[row["source_id"]] for row in baseline
    ]
    valid_count = len(rows)
    total_count = len(baseline)
    valid_only = {
        key: value
        for key, value in result.items()
        if key != "predictions"
    }
    result["base"] = scale_metrics(
        result["base"], valid_count, total_count
    )
    result["ours"] = scale_metrics(
        result["ours"], valid_count, total_count
    )
    result["delta"] = {
        key: result["ours"][key] - result["base"][key]
        for key in result["base"]
    }
    result["valid_only"] = valid_only
    result["total_queries"] = total_count
    result["valid_base_queries"] = valid_count
    result["invalid_base_queries"] = len(invalid_rows)
    result["bootstrap"] = bootstrap_delta(
        result["predictions"], args.bootstrap_samples, args.seed
    )
    result["protocol"] = "qwen3_c2b_frozen_official_eval_v1"
    result["model_type"] = model_type
    result["input_dim"] = input_dim
    result["backbone_label"] = checkpoint.get(
        "backbone_label", "Qwen3-VL-8B"
    )
    result["action_space"] = action_space
    result["objective"] = objective
    result["min_gain_to_move"] = checkpoint.get("min_gain_to_move", 0.0)
    result["core_pooling"] = checkpoint.get("core_pooling", "attention")
    result["use_outside"] = checkpoint.get("use_outside", True)
    result["shared_heads"] = checkpoint.get("shared_heads", False)
    result["use_geometry"] = checkpoint.get("use_geometry", False)
    result["baseline_sha256"] = hashlib.sha256(
        baseline_path.read_bytes()
    ).hexdigest()
    result["checkpoint_sha256"] = hashlib.sha256(
        checkpoint_path.read_bytes()
    ).hexdigest()
    result["intervention"] = args.intervention
    result["intervention_protocol"] = (
        "deterministic_cross_video_duration_frame_matched_v1"
        if args.intervention == "video_feature_matched_shuffle"
        else "deterministic_cross_video_cyclic_derangement_v1"
        if intervention_donors is not None
        else "role_mask_swap_v1"
        if args.intervention == "inside_outside_swap"
        else "constant_zero_feature_head_v1"
        if args.intervention == "head_bias_only"
        else "none"
    )
    result["intervention_cross_video_verified"] = (
        all(
            donor["video_id"] != row["video_id"]
            for row in rows
            for donor in [intervention_donors[row["source_id"]]]
        )
        if intervention_donors is not None
        else None
    )
    result["intervention_donor_distance"] = donor_distance_summary(
        donor_diagnostics
    )
    result["matched_donor_seed"] = (
        args.matched_donor_seed
        if args.intervention == "video_feature_matched_shuffle"
        else None
    )
    result["matched_donor_pool_size"] = (
        args.matched_donor_pool_size
        if args.intervention == "video_feature_matched_shuffle"
        else None
    )
    result["raw_logits_included"] = args.include_logits
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    summary = {key: value for key, value in result.items() if key != "predictions"}
    print("QWEN3_C2B_FROZEN_EVAL_PASS")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
