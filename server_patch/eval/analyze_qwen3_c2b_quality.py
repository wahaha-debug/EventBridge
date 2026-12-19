#!/usr/bin/env python3
"""Analyze Qwen3 Core2Boundary gains by initial proposal quality."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


EPS = 1e-9
QUALITY_BINS = (
    ("invalid", None, None),
    ("[0,.3)", 0.0, 0.3),
    ("[.3,.5)", 0.3, 0.5),
    ("[.5,.7)", 0.5, 0.7),
    ("[.7,.9)", 0.7, 0.9),
    ("[.9,1]", 0.9, 1.0 + EPS),
)


def valid_span(span):
    return (
        isinstance(span, list)
        and len(span) == 2
        and all(isinstance(value, (int, float)) for value in span)
        and all(math.isfinite(value) for value in span)
        and span[1] > span[0]
    )


def temporal_iou(span, gt):
    if not valid_span(span) or not valid_span(gt):
        return 0.0
    intersection = max(0.0, min(span[1], gt[1]) - max(span[0], gt[0]))
    union = max(span[1], gt[1]) - min(span[0], gt[0])
    return intersection / union if union > 0 else 0.0


def quality_bin(base_iou, is_valid):
    if not is_valid:
        return "invalid"
    for name, lower, upper in QUALITY_BINS[1:]:
        if lower <= base_iou < upper:
            return name
    raise ValueError(f"base IoU outside [0,1]: {base_iou}")


def endpoint_change(draft, pred):
    if not valid_span(draft) or not valid_span(pred):
        return "none"
    left = abs(draft[0] - pred[0]) > EPS
    right = abs(draft[1] - pred[1]) > EPS
    if left and right:
        return "both"
    if left:
        return "left_only"
    if right:
        return "right_only"
    return "none"


def summarize_rows(rows):
    count = len(rows)
    if not count:
        return {
            "count": 0,
            "fraction": 0.0,
            "base_mIoU": None,
            "refined_mIoU": None,
            "delta_mIoU": None,
            "changed": 0,
            "preserved": 0,
            "helped": 0,
            "hurt": 0,
            "neutral": 0,
            "helped_over_hurt": None,
            "hurt_rate_among_changed": None,
        }
    changed = sum(row["change"] != "none" for row in rows)
    helped = sum(row["delta_iou"] > EPS for row in rows)
    hurt = sum(row["delta_iou"] < -EPS for row in rows)
    base = sum(row["base_iou"] for row in rows) / count
    refined = sum(row["refined_iou"] for row in rows) / count
    return {
        "count": count,
        "fraction": None,
        "base_mIoU": 100.0 * base,
        "refined_mIoU": 100.0 * refined,
        "delta_mIoU": 100.0 * (refined - base),
        "changed": changed,
        "preserved": count - changed,
        "helped": helped,
        "hurt": hurt,
        "neutral": count - helped - hurt,
        "helped_over_hurt": helped / hurt if hurt else None,
        "hurt_rate_among_changed": hurt / changed if changed else None,
    }


def summarize_global_contribution(rows, total_queries):
    """Report a subset's additive contribution to full-split mIoU change."""
    summary = summarize_rows(rows)
    delta_sum = math.fsum(row["delta_iou"] for row in rows)
    summary["global_delta_contribution_mIoU"] = (
        100.0 * delta_sum / total_queries
    )
    return summary


def analyze_result(dataset, result):
    rows = []
    source_ids = set()
    for prediction in result["predictions"]:
        source_id = prediction["source_id"]
        if source_id in source_ids:
            raise ValueError(f"duplicate source_id: {source_id}")
        source_ids.add(source_id)
        gt = prediction["gt"]
        draft = prediction.get("draft")
        pred = prediction.get("pred")
        draft_valid = valid_span(draft)
        base_iou = temporal_iou(draft, gt)
        refined_iou = temporal_iou(pred, gt)
        rows.append(
            {
                "source_id": source_id,
                "valid": draft_valid,
                "base_iou": base_iou,
                "refined_iou": refined_iou,
                "delta_iou": refined_iou - base_iou,
                "quality_bin": quality_bin(base_iou, draft_valid),
                "change": endpoint_change(draft, pred),
            }
        )

    if len(rows) != int(result.get("total_queries", len(rows))):
        raise ValueError("prediction count does not match total_queries")

    by_quality = {}
    for name, _, _ in QUALITY_BINS:
        summary = summarize_global_contribution(
            [row for row in rows if row["quality_bin"] == name],
            len(rows),
        )
        summary["fraction"] = summary["count"] / len(rows)
        by_quality[name] = summary

    contribution_groups = {}
    for name, predicate in (
        (
            "invalid",
            lambda row: not row["valid"],
        ),
        (
            "valid_base_iou_lt_0.9",
            lambda row: row["valid"] and row["base_iou"] < 0.9,
        ),
        (
            "valid_base_iou_ge_0.9",
            lambda row: row["valid"] and row["base_iou"] >= 0.9,
        ),
        (
            "valid_base_iou_0.3_to_0.7",
            lambda row: (
                row["valid"] and 0.3 <= row["base_iou"] < 0.7
            ),
        ),
    ):
        summary = summarize_global_contribution(
            [row for row in rows if predicate(row)], len(rows)
        )
        summary["fraction"] = summary["count"] / len(rows)
        contribution_groups[name] = summary

    strong = {}
    for name, threshold in (
        ("base_iou_ge_0.7", 0.7),
        ("base_iou_ge_0.9", 0.9),
        ("base_iou_eq_1.0", 1.0 - EPS),
    ):
        summary = summarize_rows(
            [
                row
                for row in rows
                if row["valid"] and row["base_iou"] >= threshold
            ]
        )
        summary["fraction"] = summary["count"] / len(rows)
        strong[name] = summary

    change_distribution = Counter(row["change"] for row in rows)
    change_effect = {}
    for change in ("none", "left_only", "right_only", "both"):
        summary = summarize_rows(
            [row for row in rows if row["change"] == change]
        )
        summary["fraction"] = summary["count"] / len(rows)
        change_effect[change] = summary

    recomputed = summarize_rows(rows)
    expected = result["ours"]["mIoU"]
    if abs(recomputed["refined_mIoU"] - expected) > 1e-6:
        raise ValueError(
            f"recomputed mIoU {recomputed['refined_mIoU']} != {expected}"
        )

    closed_delta = math.fsum(
        contribution_groups[name]["global_delta_contribution_mIoU"]
        for name in (
            "invalid",
            "valid_base_iou_lt_0.9",
            "valid_base_iou_ge_0.9",
        )
    )
    if abs(closed_delta - recomputed["delta_mIoU"]) > 1e-9:
        raise ValueError(
            "proposal-quality contribution groups do not close to overall delta"
        )

    return {
        "dataset": dataset,
        "total_queries": len(rows),
        "quality_bins": by_quality,
        "global_delta_contribution": contribution_groups,
        "global_delta_contribution_closure_mIoU": closed_delta,
        "strong_proposal_preservation": strong,
        "endpoint_change_distribution": dict(change_distribution),
        "endpoint_change_effect": change_effect,
        "recomputed_overall": recomputed,
    }


def latex_value(value, digits=2):
    return "--" if value is None else f"{value:.{digits}f}"


def write_latex(analyses, path):
    lines = [
        "% Generated by analyze_qwen3_c2b_quality.py; do not edit manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\caption{Refinement by initial proposal quality on official splits. "
        r"All rows use fixed paired Qwen3 predictions. Harm is the fraction "
        r"of changed proposals whose IoU decreases.}",
        r"\label{tab:qwen3-quality-bins}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Dataset & Base IoU bin & $N$ & Base mIoU & Ours mIoU & "
        r"$\Delta$mIoU & Help/Hurt & Harm (\%)\\",
        r"\midrule",
    ]
    for dataset_index, analysis in enumerate(analyses):
        for bin_index, (name, _, _) in enumerate(QUALITY_BINS):
            row = analysis["quality_bins"][name]
            ratio = row["helped_over_hurt"]
            ratio_text = "--" if ratio is None else f"{ratio:.2f}"
            harm = row["hurt_rate_among_changed"]
            lines.append(
                "{} & {} & {:,} & {} & {} & {:+.2f} & {}/{} ({}) & {}\\\\".format(
                    analysis["dataset"] if bin_index == 0 else "",
                    name,
                    row["count"],
                    latex_value(row["base_mIoU"]),
                    latex_value(row["refined_mIoU"]),
                    row["delta_mIoU"] or 0.0,
                    row["helped"],
                    row["hurt"],
                    ratio_text,
                    "--" if harm is None else f"{100.0 * harm:.1f}",
                )
            )
        if dataset_index < len(analyses) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        nargs=2,
        metavar=("DATASET", "RESULT_JSON"),
        required=True,
    )
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_tex", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    analyses = []
    inputs = {}
    for dataset, result_path in args.input:
        path = Path(result_path)
        result = json.loads(path.read_text())
        analyses.append(analyze_result(dataset, result))
        inputs[dataset] = str(path.resolve())
    payload = {
        "protocol": "qwen3_c2b_proposal_quality_v1",
        "inputs": inputs,
        "analyses": analyses,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n")
    output_tex = Path(args.output_tex)
    output_tex.parent.mkdir(parents=True, exist_ok=True)
    write_latex(analyses, output_tex)
    print("QWEN3_C2B_PROPOSAL_QUALITY_PASS")


if __name__ == "__main__":
    main()
