#!/usr/bin/env python3
"""Paired video-cluster bootstrap for frozen Core2Boundary predictions."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


METRICS = ("mIoU", "R@0.3", "R@0.5", "R@0.7")


def valid_span(span):
    return (
        isinstance(span, list)
        and len(span) == 2
        and all(isinstance(value, (int, float)) for value in span)
        and all(math.isfinite(value) for value in span)
        and 0.0 <= float(span[0]) < float(span[1])
    )


def segment_iou(span, target):
    if not valid_span(span) or not valid_span(target):
        return 0.0
    intersection = max(
        0.0,
        min(float(span[1]), float(target[1]))
        - max(float(span[0]), float(target[0])),
    )
    union = max(float(span[1]), float(target[1])) - min(
        float(span[0]), float(target[0])
    )
    return intersection / union if union > 0 else 0.0


def metric_deltas(row):
    base = segment_iou(row["draft"], row["gt"])
    refined = segment_iou(row["pred"], row["gt"])
    return (
        refined - base,
        int(refined >= 0.3) - int(base >= 0.3),
        int(refined >= 0.5) - int(base >= 0.5),
        int(refined >= 0.7) - int(base >= 0.7),
    )


def cluster_bootstrap(rows, samples=10000, seed=2027):
    clusters = defaultdict(list)
    source_ids = set()
    for row in rows:
        source_id = row["source_id"]
        if source_id in source_ids:
            raise ValueError(f"duplicate source_id: {source_id}")
        source_ids.add(source_id)
        clusters[row["video_id"]].append(metric_deltas(row))
    if not clusters:
        raise ValueError("no prediction rows")

    cluster_stats = []
    for deltas in clusters.values():
        totals = tuple(
            sum(delta[index] for delta in deltas)
            for index in range(len(METRICS))
        )
        cluster_stats.append((totals, len(deltas)))
    points = {
        metric: 100.0
        * sum(totals[index] for totals, _ in cluster_stats)
        / len(rows)
        for index, metric in enumerate(METRICS)
    }
    generator = random.Random(seed)
    cluster_count = len(cluster_stats)
    draws = {metric: [] for metric in METRICS}
    for _ in range(samples):
        delta_sums = [0.0] * len(METRICS)
        query_count = 0
        for _ in range(cluster_count):
            totals, count = cluster_stats[generator.randrange(cluster_count)]
            for index, total in enumerate(totals):
                delta_sums[index] += total
            query_count += count
        for index, metric in enumerate(METRICS):
            draws[metric].append(100.0 * delta_sums[index] / query_count)
    metric_reports = {}
    for metric in METRICS:
        values = sorted(draws[metric])
        metric_reports[metric] = {
            "point_delta": points[metric],
            "delta_95_ci": [
                values[int(0.025 * samples)],
                values[int(0.975 * samples) - 1],
            ],
            "fraction_delta_le_zero": sum(
                value <= 0 for value in values
            )
            / samples,
        }
    miou = metric_reports["mIoU"]
    return {
        "unit": "video",
        "samples": samples,
        "seed": seed,
        "video_count": cluster_count,
        "query_count": len(rows),
        "point_delta_mIoU": miou["point_delta"],
        "delta_mIoU_95_ci": miou["delta_95_ci"],
        "fraction_delta_le_zero": miou["fraction_delta_le_zero"],
        "metrics": metric_reports,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result",
        action="append",
        required=True,
        help="Dataset and frozen result path as NAME=PATH.",
    )
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")

    datasets = {}
    for value in args.result:
        name, separator, raw_path = value.partition("=")
        if not separator or not name:
            parser.error("--result must use NAME=PATH")
        path = Path(raw_path)
        payload = json.loads(path.read_text())
        report = cluster_bootstrap(
            payload["predictions"], args.samples, args.seed
        )
        for metric in METRICS:
            if not math.isclose(
                report["metrics"][metric]["point_delta"],
                float(payload["delta"][metric]),
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"{metric} point estimate mismatch for {name}"
                )
        report["result"] = str(path)
        report["query_bootstrap_95_ci"] = payload["bootstrap"][
            "delta_mIoU_95_ci"
        ]
        datasets[name] = report

    output = {
        "protocol": "qwen3_c2b_paired_video_cluster_bootstrap_v2",
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "QWEN3_C2B_CLUSTER_BOOTSTRAP_PASS",
        " ".join(
            f"{name}:{item['delta_mIoU_95_ci'][0]:.6f}"
            for name, item in datasets.items()
        ),
    )


if __name__ == "__main__":
    main()
