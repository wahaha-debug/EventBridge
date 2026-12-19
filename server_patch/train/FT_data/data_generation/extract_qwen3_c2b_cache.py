#!/usr/bin/env python3
"""Cache temporally pooled Qwen3-VL video tokens for Core2Boundary."""

import argparse
import hashlib
import json
from pathlib import Path


def stable_shard(value, num_shards):
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % num_shards


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def query_text(row):
    if "query" in row:
        return row["query"].strip()
    content = row["messages"][0]["content"].replace("<video>", "").strip()
    marker = "event:"
    if marker in content.lower():
        index = content.lower().rfind(marker)
        content = content[index + len(marker) :]
    return content.strip()


def query_id(row):
    return row["query_source_id"] if "query_source_id" in row else row["source_id"]


def load_records(paths):
    videos = {}
    queries = {}
    for path in paths:
        for row in json.loads(Path(path).read_text()):
            video_id = row["video_id"]
            video_path = row.get("video_path") or row["videos"][0]
            duration = float(row["duration"])
            record = videos.setdefault(
                video_id,
                {
                    "video_id": video_id,
                    "video_path": video_path,
                    "duration": duration,
                    "queries": {},
                },
            )
            assert record["video_path"] == video_path
            record["queries"][query_id(row)] = query_text(row)
            queries[query_id(row)] = query_text(row)
    return videos, queries


def prepare_video(processor, record, fps, min_tokens, max_tokens):
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": record["video_path"],
                    "fps": fps,
                },
                {"type": "text", "text": "Describe the video."},
            ],
        }
    ]
    processor.video_processor.size = {
        "longest_edge": max_tokens * 32 * 32 * 2,
        "shortest_edge": min_tokens * 32 * 32 * 2,
    }
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images, video_pairs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    videos = [pair[0] for pair in video_pairs]
    metadata = [pair[1] for pair in video_pairs]
    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        video_metadata=metadata,
        **video_kwargs,
        padding=True,
        return_tensors="pt",
    )
    return inputs, metadata


def temporal_pool(video_tokens, grid_thw, spatial_merge_size):
    temporal, height, width = map(int, grid_thw.tolist())
    tokens_per_step = height * width // spatial_merge_size**2
    assert video_tokens.shape[0] == temporal * tokens_per_step
    return video_tokens.reshape(temporal, tokens_per_step, -1).mean(dim=1)


def first_video_embeddings(video_features):
    """Normalize Qwen3-VL video feature returns across Transformers versions."""
    if hasattr(video_features, "pooler_output"):
        embeddings = video_features.pooler_output
    elif isinstance(video_features, (tuple, list)):
        embeddings = video_features[0]
    else:
        embeddings = video_features

    if isinstance(embeddings, (tuple, list)):
        if not embeddings:
            raise ValueError("video feature payload is empty")
        return embeddings[0]
    if embeddings.ndim == 3:
        if embeddings.shape[0] != 1:
            raise ValueError(
                "cache extractor expects one video per processor call"
            )
        return embeddings[0]
    if embeddings.ndim != 2:
        raise ValueError(
            f"unexpected video feature shape: {tuple(embeddings.shape)}"
        )
    return embeddings


def atomic_torch_save(path, value):
    import os
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--min-visual-tokens", type=int, default=256)
    parser.add_argument("--max-visual-tokens", type=int, default=4096)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument(
        "--attn-implementation",
        choices=("eager", "sdpa"),
        default="sdpa",
        help="Attention backend; eager is the H20G-compatible Qwen3-VL-32B path.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="Model compute dtype; float32 is the BF16 Conv3d compatibility path.",
    )
    args = parser.parse_args()

    model_dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    all_videos, _ = load_records(args.datasets)
    selected = [
        record
        for video_id, record in sorted(all_videos.items())
        if stable_shard(video_id, args.num_shards) == args.shard_index
    ]
    if args.max_videos is not None:
        selected = selected[: args.max_videos]

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=model_dtype,
        attn_implementation=args.attn_implementation,
    )
    adapter_sha = None
    protocol = "qwen3_c2b_frame_cache_v1"
    if args.adapter:
        from peft import PeftModel

        adapter_weight = Path(args.adapter) / "adapter_model.safetensors"
        if not adapter_weight.is_file():
            raise FileNotFoundError(adapter_weight)
        adapter_sha = file_sha256(adapter_weight)
        model = PeftModel.from_pretrained(model, args.adapter)
        protocol = "qwen3_c2b_frame_cache_adapter_aligned_v2"
    model = model.cuda().eval()
    backbone = model.get_base_model() if args.adapter else model
    processor = AutoProcessor.from_pretrained(args.model)
    output_path = Path(args.output)
    cache = {
        "protocol": protocol,
        "model": str(Path(args.model).resolve()),
        "adapter": str(Path(args.adapter).resolve()) if args.adapter else None,
        "adapter_sha256": adapter_sha,
        "visual_adapter_applied": bool(args.adapter),
        "compute_dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "videos": {},
    }
    if output_path.exists():
        cache = torch.load(output_path, map_location="cpu", weights_only=True)
        if args.adapter:
            expected = {
                "protocol": protocol,
                "model": str(Path(args.model).resolve()),
                "adapter": str(Path(args.adapter).resolve()),
                "adapter_sha256": adapter_sha,
                "visual_adapter_applied": True,
                "compute_dtype": args.dtype,
                "attn_implementation": args.attn_implementation,
            }
            if any(cache.get(key) != value for key, value in expected.items()):
                raise ValueError("existing cache model/adapter provenance drift")
        elif (
            cache.get("protocol") != protocol
            or cache.get("compute_dtype") != args.dtype
            or cache.get("attn_implementation", "sdpa")
            != args.attn_implementation
        ):
            raise ValueError("existing legacy base-cache protocol/dtype drift")

    for record in selected:
        video_id = record["video_id"]
        if video_id in cache["videos"] and "error" not in cache["videos"][video_id]:
            continue
        try:
            inputs, _ = prepare_video(
                processor,
                record,
                args.fps,
                args.min_visual_tokens,
                args.max_visual_tokens,
            )
            pixel_values = inputs.pixel_values_videos.cuda()
            grid = inputs.video_grid_thw.cuda()
            with torch.inference_mode():
                video_features = backbone.model.get_video_features(
                    pixel_values, grid
                )
                embeddings = first_video_embeddings(video_features)
                pooled = temporal_pool(
                    embeddings,
                    grid[0],
                    backbone.model.visual.spatial_merge_size,
                )
                query_embeddings = {}
                for key, text in sorted(record["queries"].items()):
                    ids = processor.tokenizer(
                        text,
                        add_special_tokens=False,
                        return_tensors="pt",
                    ).input_ids.cuda()
                    token_embeddings = (
                        backbone.model.language_model.embed_tokens(ids)
                    )
                    query_embeddings[key] = (
                        token_embeddings.mean(dim=1).squeeze(0).cpu().half()
                    )
            cache["videos"][video_id] = {
                "video_path": record["video_path"],
                "duration": record["duration"],
                "frame_tokens": pooled.cpu().half(),
                "frame_timestamps": torch.linspace(
                    0.0,
                    record["duration"],
                    pooled.shape[0],
                    dtype=torch.float32,
                ),
                "grid_thw": grid[0].cpu(),
                # Decoder-specific metadata may contain non-tensor objects.
                "queries": query_embeddings,
            }
        except Exception as error:
            cache["videos"][video_id] = {
                "error": f"{type(error).__name__}: {error}"
            }
        atomic_torch_save(output_path, cache)
        item = cache["videos"][video_id]
        print(
            f"{len(cache['videos'])}/{len(selected)}",
            video_id,
            tuple(item.get("frame_tokens", torch.empty(0)).shape),
            item.get("error", ""),
            flush=True,
        )


if __name__ == "__main__":
    main()
