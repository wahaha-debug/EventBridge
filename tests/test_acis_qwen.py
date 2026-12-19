"""Optional offline integration test with a tiny random Qwen3-VL and a local video."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server_patch" / "train"))
import train_qwen3_acis as acis

try:
    import av
    import numpy as np
    import qwen_vl_utils
    from peft import LoraConfig, PeftModel, get_peft_model
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import (
        Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen3VLConfig,
        Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLVideoProcessor,
    )
except ImportError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("install requirements-acis.txt to run the Qwen3-VL test")


def make_video(path):
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream("mpeg4", rate=2)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(8):
            frame = av.VideoFrame.from_ndarray(
                np.full((64, 64, 3), 20 * i, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def make_locator(root):
    base = root / "base"
    base.mkdir()
    # Local byte vocabulary and a minimal chat template. No model downloads.
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
                "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    vocab = {item: i for i, item in enumerate(sorted(ByteLevel.alphabet()) + specials)}
    (base / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (base / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = Qwen2TokenizerFast(
        vocab_file=str(base / "vocab.json"), merges_file=str(base / "merges.txt"),
        additional_special_tokens=specials[1:], eos_token="<|im_end|>",
    )
    template = ("<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
                "{{ messages[0]['content'][1]['text'] }}<|im_end|>\n<|im_start|>assistant\n")
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16),
        video_processor=Qwen3VLVideoProcessor(), tokenizer=tokenizer, chat_template=template,
    )
    processor.save_pretrained(base)
    config = Qwen3VLConfig(
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                           out_hidden_size=32, num_position_embeddings=64,
                           deepstack_visual_indexes=[0]),
        text_config=dict(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                         head_dim=16, max_position_embeddings=4096,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]}),
        vision_start_token_id=vocab["<|vision_start|>"], vision_end_token_id=vocab["<|vision_end|>"],
        image_token_id=vocab["<|image_pad|>"], video_token_id=vocab["<|video_pad|>"],
    )
    model = Qwen3VLForConditionalGeneration(config)
    model.save_pretrained(base)
    lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    get_peft_model(model, lora).save_pretrained(root / "sft", save_embedding_layers=False)


class AdapterIntegration(unittest.TestCase):
    def test_video_training_and_reload(self):
        torch.set_num_threads(1)
        torch.manual_seed(37)
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            make_locator(d)
            make_video(d / "clip.mp4")
            rows = [dict(source_id=str(i), video_id="v", video_path=str(d / "clip.mp4"),
                         query=q, duration=4, span=[i, i + 1], answer=f"{i} to {i+1} seconds.")
                    for i, q in enumerate(("a", "b", "c"))]
            (d / "fit.json").write_text(json.dumps(rows), encoding="utf-8")
            argv = ["--fit", str(d / "fit.json"), "--model", str(d / "base"),
                    "--sft-adapter", str(d / "sft"), "--output", str(d / "run"),
                    "--dataset", "charades", "--device", "cpu", "--batch-size", "2",
                    "--max-frames", "4"]
            snapshots = {}
            load = acis.load_locator

            def trace(args, device):
                model, processor = load(args, device)
                snapshots["before"] = {n: p.detach().clone() for n, p in model.named_parameters()}
                snapshots["model"] = model
                return model, processor

            with patch.object(acis, "load_locator", trace), contextlib.redirect_stdout(io.StringIO()):
                acis.main(argv)
            report = json.loads((d / "run/summary.json").read_text(encoding="utf-8"))
            self.assertEqual([step["queries"] for step in report["history"]], [2, 1])
            self.assertTrue(all(step["inverse"] > 0 for step in report["history"]))
            model = snapshots["model"]
            changed = [n for n, p in model.named_parameters()
                       if not torch.equal(p, snapshots["before"][n])]
            self.assertTrue(changed)
            self.assertTrue(all(".language_model.layers." in n and ".lora_" in n for n in changed))
            base = Qwen3VLForConditionalGeneration.from_pretrained(d / "base")
            loaded = PeftModel.from_pretrained(base, str(d / "run/adapter"))
            saved = dict(loaded.named_parameters())
            for name, p in model.named_parameters():
                if p.requires_grad:
                    torch.testing.assert_close(p, saved[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
