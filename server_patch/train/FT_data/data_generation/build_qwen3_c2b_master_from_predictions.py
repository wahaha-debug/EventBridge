#!/usr/bin/env python3
"""Replace C2B training drafts with frozen Qwen3 prediction spans."""

import argparse
import hashlib
import json
from pathlib import Path


def replace_drafts(master_rows, prediction_rows, draft_source):
    predictions = {row["source_id"]: row for row in prediction_rows}
    if len(predictions) != len(prediction_rows):
        raise ValueError("duplicate prediction source_id")
    known = {row["source_id"] for row in master_rows}
    missing = set(predictions) - known
    if missing:
        raise ValueError(f"predictions absent from master: {len(missing)}")

    output = []
    replaced = 0
    for source in master_rows:
        row = dict(source)
        prediction = predictions.get(row["source_id"])
        if prediction is not None:
            span = prediction["pred"]
            if len(span) != 2 or span[0] >= span[1]:
                raise ValueError(f"invalid prediction: {row['source_id']}")
            row["draft_span"] = list(map(float, span))
            row["draft_source"] = draft_source
            replaced += 1
        output.append(row)
    if replaced != len(predictions):
        raise AssertionError("not all drafts were replaced")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", nargs="+", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--draft-source",
        default="Qwen3-VL-8B SFT fit prediction",
    )
    args = parser.parse_args()

    master_rows = []
    for path in args.master:
        master_rows.extend(json.loads(Path(path).read_text()))
    source_ids = [row["source_id"] for row in master_rows]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("duplicate source_id across master annotations")
    prediction_rows = json.loads(Path(args.predictions).read_text())
    output_rows = replace_drafts(
        master_rows,
        prediction_rows,
        args.draft_source,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_rows, indent=2) + "\n")
    print(
        json.dumps(
            {
                "master_rows": len(output_rows),
                "replaced_drafts": len(prediction_rows),
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
