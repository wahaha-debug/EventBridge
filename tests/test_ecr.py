"""Offline contract tests. These synthetic tensors are not experiment results."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from torch.nn import functional as F

TRAIN = Path(__file__).resolve().parents[1] / "server_patch" / "train"
sys.path.insert(0, str(TRAIN))
import train_qwen3_c2b as t

torch.set_num_threads(1)


def dump(folder, filename, obj):
    path = folder / filename
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def make_fixture(folder, dimension=12):
    """Small, disjoint fit/dev splits with shared and per-query frozen features."""
    rng = torch.Generator().manual_seed(5)
    videos, master, fit, dev, prefs = {}, [], [], [], []
    for i, target in enumerate(([1, 9], [2, 8], [3, 7], [2, 9], [1, 7], [3, 8],
                                [2, 9], [2, 8], [1, 7], [3, 8])):
        q, v = f"q{i}", f"v{i}"
        times = torch.arange(0, 10, 1 + i % 3).float()
        frames = torch.randn(len(times), dimension, generator=rng).half()
        video = {"queries": {q: torch.randn(dimension, generator=rng).half()}}
        if i % 2:
            video.update(query_frame_tokens={q: frames}, query_frame_timestamps={q: times})
        else:
            video.update(frame_tokens=frames, frame_timestamps=times)
        videos[v] = video
        shared = dict(source_id=q, video_id=v, duration=10.0, query="测试动作 " + q)
        master.append(dict(**shared, gt_span=target, draft_span=[2, 8]))
        if i >= 6:
            dev.append(dict(**shared, span=target, pred=[2, 8]))
        for side in ("left", "right"):
            (fit if i < 6 else prefs).append(dict(query_source_id=q, boundary_side=side,
                                                chosen_move="keep", draft_span=[2, 8], video_id=v))
    shards = folder / "shards"
    shards.mkdir()
    torch.save({"videos": videos}, shards / "cache_00.pt")
    for name, items in [("fit", fit), ("master", master), ("dev", dev), ("prefs", prefs)]:
        dump(folder, name + ".json", items)
    return master, dev


def train_args(d, folder="run"):
    return ["--cache", d, "--fit", d/"fit.json", "--master-annotation", d/"master.json",
            "--dev-preferences", d/"prefs.json", "--dev-baseline", d/"dev.json",
            "--output", d/folder, "--hidden-dim", 16, "--batch-size", 4,
            "--eval-batch-size", 2, "--epochs", 2, "--device", "cpu", "--num-workers", 0]


def run_cli(filename, args, expect_success=True):
    call = [sys.executable, "-B", str(TRAIN / filename)] + list(map(str, args))
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.run(call, env=env, capture_output=True, text=True, encoding="utf8", timeout=150)
    if (p.returncode == 0) != expect_success:
        raise AssertionError(p.stdout[-750:] + p.stderr[-1800:])
    return p


class RefinerTest(unittest.TestCase):
    def test_labels_and_pairs(self):
        with tempfile.TemporaryDirectory() as path:
            d = Path(path)
            master, dev = make_fixture(d)
            cache = t.load_cache(d)
            data = t.OracleActionDataset(d/"fit.json", d/"master.json", cache)
            self.assertEqual([r["label"] for r in data.rows[:6]], [0, 0, 1, 1, 2, 2])
            pairs = t.PairedEndpoints(data)
            self.assertEqual(len(pairs), 6)
            batch = t.collate_pairs([pairs[0], pairs[3]])
            self.assertEqual(batch["label"].tolist(), [0, 1])
            self.assertEqual(batch["right_label"].tolist(), [0, 0])
            self.assertEqual(t.select_oracle_candidate([(1.,0,1),(1.,1,1),(1.,2,1)],1,0.)[1],1)
            devrows = t.prediction_rows(d/"prefs.json", {r["source_id"]:r for r in master})
            self.assertEqual([r["source_id"] for r in devrows], [r["source_id"] for r in dev])

    def test_loss_and_gradients(self):
        logits = torch.randn(2, 4, 3, requires_grad=True)
        left = torch.tensor([0, 1, 1, 2])
        right = torch.tensor([2, 0, 1, 2])
        got = t.paired_endpoint_loss(logits, left, right)
        want = F.cross_entropy(logits[0], left) + F.cross_entropy(logits[1], right)
        torch.testing.assert_close(got, want)
        got.backward()
        self.assertTrue((logits.grad.abs().sum((1,2)) > 0).all())

    def test_gate_iou_and_invalid(self):
        row = dict(source_id="q", draft=[2., 8.], duration=10., gt_spans=[[0.,1.],[1.,9.]])
        heads = {"q": (torch.tensor([1.,0.,0.]), torch.tensor([0.,0.,0.]))}
        equal = float(heads["q"][0].softmax(-1)[0])
        decision = t.evaluate([row], heads, equal)["predictions"][0]
        self.assertEqual(decision["pred"], [1.,8.])
        self.assertEqual((decision["left_action"],decision["right_action"]), (0,1))
        self.assertEqual(t.evaluate([row], heads, equal+1e-6)["changed"], 0)
        invalid = dict(row, source_id="bad", draft=None, skipped_invalid_base=True)
        result = t.evaluate([row, invalid], heads, equal)
        self.assertAlmostEqual(result["ours"]["mIoU"], 43.75)
        self.assertEqual(result["ours"]["R@0.7"], 50.)
        self.assertEqual(t.metrics([.7])["R@0.7"], 100.)
        self.assertEqual(t.apply_actions([2,3],2,2,10), [2,3])
        self.assertEqual(t.apply_actions([.3,8],0,0,9), [0,9])
        self.assertEqual(t.apply_actions([10,50],0,0,100), [6,54])

    def test_selection_rank_and_multigt(self):
        def rank(miou, recall, hurt):
            return t.threshold_candidate_rank(
                {"ours":{"mIoU":miou,"R@0.7":recall},"hurt":hurt}, "miou_first")
        self.assertGreater(rank(2, 0, 3), rank(1, 100, 0))
        self.assertGreater(rank(2, 1, 3), rank(2, 0, 0))
        self.assertGreater(rank(2, 1, 2), rank(2, 1, 3))
        row = dict(source_id="x",video_id="v",draft=[1.,2.],duration=3.,gt_spans=[[0.,1.],[1.,2.]])
        keep = torch.tensor([-2.,2.,-2.])
        self.assertEqual(t.evaluate([row], {"x":(keep,keep)}, .4)["ours"]["mIoU"], 100.)
        with tempfile.TemporaryDirectory() as path:
            d = Path(path)
            no_prediction = dump(d, "bad.json", [{"source_id":"x","video_id":"v","duration":3.}])
            with self.assertRaisesRegex(ValueError, "missing baseline"):
                t.prediction_rows(no_prediction, {"x":dict(row,draft_span=[1.,2.])})

    def test_paper_shape(self):
        refiner = t.Core2Boundary(input_dim=4096, hidden_dim=512)
        self.assertEqual(sum(p.numel() for p in refiner.parameters()), 7902222)
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            master, _ = make_fixture(folder, dimension=4096)
            cache = t.load_cache(folder)
            rows = t.prediction_rows(folder/"dev.json", {r["source_id"]:r for r in master})
            result = t.infer(refiner, rows, cache, torch.device("cpu"), 2)
            self.assertEqual(result["q6"][0].shape, (3,))
            self.assertEqual(result["q6"][1].shape, (3,))

    def test_cli_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as path:
            d = Path(path)
            master, dev = make_fixture(d)
            out = d/"run"
            run_cli("train_qwen3_c2b.py",train_args(d))
            info = read(out/"summary.json")
            ckpt = torch.load(out/"core2boundary.pt", map_location="cpu", weights_only=True)
            self.assertTrue(info["paired_endpoints"])
            self.assertEqual(info["dev_queries"],4)
            self.assertEqual(info["selected_epoch"], ckpt["selected_epoch"])
            self.assertEqual(hashlib.sha256((out/"core2boundary.pt").read_bytes()).hexdigest(),
                             info["checkpoint_sha256"])
            history = read(out/"dev_epoch_search.json")
            self.assertEqual(len(history),2)
            candidates = [(e["epoch"], c) for e in history for c in e["thresholds"]]
            winner = max(candidates, key=lambda p:(p[1]["ours"]["mIoU"],p[1]["ours"]["R@0.7"],-p[1]["hurt"]))
            self.assertEqual((info["selected_epoch"],info["selected_threshold"]),
                             (winner[0],winner[1]["threshold"]))
            for mode in ("", "_multigt"):
                split = dev if not mode else [dict(r,span=[r["span"]]) for r in dev]
                baseline = dump(d, "check.json", split)
                filename = "eval_qwen3_c2b" + mode + "_checkpoint.py"
                args = ["--cache", d, "--baseline", baseline, "--checkpoint", out/"core2boundary.pt",
                        "--threshold", info["selected_threshold"], "--device", "cpu",
                        "--batch-size", 2, "--bootstrap-samples", 20, "--output", d/(mode+"result.json")]
                run_cli(filename, args)
                report = read(d/(mode+"result.json"))
                self.assertEqual(report["ours"], info["dev"]["ours"])
                self.assertEqual([r["pred"] for r in report["predictions"]],
                                 [r["pred"] for r in read(out/"dev_predictions.json")])
            run_cli("../eval/analyze_qwen3_cluster_bootstrap.py",
                    ["--result", f"test={d / 'result.json'}", "--samples", 20,
                     "--output", d / "cluster.json"])
            run_cli("../eval/analyze_qwen3_c2b_quality.py",
                    ["--input", "test", d / "result.json",
                     "--output_json", d / "quality.json", "--output_tex", d / "quality.tex"])
            self.assertTrue(read(d / "cluster.json"))
            self.assertTrue(read(d / "quality.json")["analyses"])
            broken = train_args(d, "bad")
            dump(d, "dev.json", [dict(dev[0], source_id="q0",video_id="v0")])
            error = run_cli("train_qwen3_c2b.py",broken,False)
            self.assertIn("overlap",error.stderr)
            self.assertFalse((d/"bad/core2boundary.pt").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
