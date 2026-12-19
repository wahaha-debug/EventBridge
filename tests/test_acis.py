"""Offline ACIS objective and token alignment checks on synthetic inputs."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

TRAIN = Path(__file__).resolve().parents[1] / "server_patch" / "train"
sys.path.insert(0, str(TRAIN))
import train_qwen3_acis as acis


class InverseLossTests(unittest.TestCase):
    def setUp(self):
        self.question = SimpleNamespace(
            scores=(0.75, 0.25, 1.0), accepted=(True, False, True), source_index=2
        )

    def test_set_normalizes_only_over_present_options(self):
        # The two compatible letters carry 4/6 of the option probability.
        logits = torch.tensor([1.0, 2.0, 3.0]).log().requires_grad_()
        loss = acis.inverse_loss(logits, self.question, "set")
        self.assertEqual(loss.ndim, 0)
        self.assertAlmostEqual(loss.item(), -math.log(4 / 6), places=6)
        loss.backward()
        expected = torch.tensor([1 / 6 - 1 / 4, 2 / 6, 3 / 6 - 3 / 4])
        torch.testing.assert_close(logits.grad, expected)

    def test_set_stays_finite_for_tiny_accepted_mass(self):
        logits = torch.tensor([-1000.0, 0.0, -1000.0], requires_grad=True)
        loss = acis.inverse_loss(logits, self.question, "set")
        self.assertAlmostEqual(loss.item(), 1000.0 - math.log(2.0), places=3)
        loss.backward()
        torch.testing.assert_close(
            logits.grad, torch.tensor([-0.5, 1.0, -0.5]), atol=5e-5, rtol=0
        )

    def test_uninformative_questions_remain_differentiable(self):
        for count in (1, 3):
            with self.subTest(count=count):
                q = SimpleNamespace(
                    scores=(1.0,) * count, accepted=(True,) * count, source_index=0
                )
                logits = torch.arange(count, dtype=torch.float32, requires_grad=True)
                loss = acis.inverse_loss(logits, q, "set")
                self.assertEqual(loss.item(), 0.0)
                loss.backward()
                torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_empty_accepted_set_is_invalid(self):
        q = SimpleNamespace(scores=(0.1, 0.2), accepted=(False, False), source_index=0)
        with self.assertRaises(ValueError):
            acis.inverse_loss(torch.zeros(2), q, "set")

    def test_single_uses_source_and_skip_suppresses_ambiguous_questions(self):
        logits = torch.tensor([2.0, 0.0, -1.0], requires_grad=True)
        single = acis.inverse_loss(logits, self.question, "single")
        torch.testing.assert_close(single, -logits.log_softmax(0)[2])
        skipped = acis.inverse_loss(logits, self.question, "skip")
        self.assertEqual(skipped.item(), 0.0)
        q = SimpleNamespace(
            scores=(0.1, 0.2, 1.0), accepted=(False, False, True), source_index=2
        )
        torch.testing.assert_close(acis.inverse_loss(logits, q, "skip"), single)

    def test_iou_soft_includes_below_threshold_options(self):
        logits = torch.tensor([1.0, -4.0, 2.0])
        # The second option is below tau, but still gets 0.25 / 2.0 mass.
        expected = -(torch.tensor([0.375, 0.125, 0.5]) * logits.log_softmax(0)).sum()
        torch.testing.assert_close(acis.inverse_loss(logits, self.question, "iou-soft"), expected)


class StubTokenizer:
    eos_token_id = 99

    def __init__(self, overrides=None):
        self.overrides = overrides or {}

    def encode(self, text, add_special_tokens=True):
        if add_special_tokens:
            raise AssertionError("Unexpected automatic special tokens")
        return self.overrides.get(text, [ord(ch) - ord("A") + 1 for ch in text])


class TokenizationTests(unittest.TestCase):
    def test_answer_has_one_final_eos(self):
        for tokens in ([7, 8], [7, 8, 99]):
            with self.subTest(tokens=tokens):
                tokenizer = StubTokenizer({"1 to 2 seconds.": tokens})
                self.assertEqual(acis.answer_ids(tokenizer, "1 to 2 seconds."), [7, 8, 99])
        with self.assertRaises(ValueError):
            acis.answer_ids(StubTokenizer({"bad": [7, 99, 8, 99]}), "bad")

    def test_actual_option_letters_are_distinct_single_tokens(self):
        for count in (1, 4, 26):
            with self.subTest(count=count):
                self.assertEqual(acis.letter_ids(StubTokenizer(), count), list(range(1, count + 1)))
        for count in (0, 27):
            with self.subTest(count=count), self.assertRaises(ValueError):
                acis.letter_ids(StubTokenizer(), count)
        for invalid in ([1], [3, 4]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                acis.letter_ids(StubTokenizer({"B": invalid}), 2)


class PositionModel(torch.nn.Module):
    """Give each input position independent next-token logits."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(31)
        self.scores = torch.nn.Parameter(torch.randn(6, 8, generator=generator))

    def forward(self, input_ids, attention_mask, logits_to_keep=0, **kwargs):
        if attention_mask.shape != input_ids.shape or not attention_mask.all():
            raise AssertionError("The attention mask must cover the appended answer")
        self.seen = input_ids[0].tolist()
        scores = self.scores[: input_ids.size(1)]
        return SimpleNamespace(logits=scores[-logits_to_keep:].unsqueeze(0))


class LocalizationLossTests(unittest.TestCase):
    def test_causal_shift_answer_mean_and_eos(self):
        model = PositionModel()
        prompt = torch.tensor([[5, 6, 2]])
        inputs = {"input_ids": prompt, "attention_mask": torch.ones_like(prompt)}
        target = [4, 1, 7]  # 7 represents the answer end token.
        loss = acis.localization_loss(model, inputs, target)
        self.assertEqual(model.seen[:5], [5, 6, 2, 4, 1])
        # Only the last prompt position and the first two answer positions
        # predict supervised tokens. Each contributes one third of the loss.
        expected = F.cross_entropy(model.scores[2:5], torch.tensor(target))
        torch.testing.assert_close(loss, expected)
        expected_grad = torch.autograd.grad(expected, model.scores)[0]
        loss.backward()
        torch.testing.assert_close(model.scores.grad, expected_grad)


class ProtocolTests(unittest.TestCase):
    def test_actual_letters_only_at_first_answer_position(self):
        def forward(*, logits_to_keep, use_cache):
            self.assertEqual(logits_to_keep, 1)
            self.assertFalse(use_cache)
            # Large distractors at a different step, outside the letter set,
            # and at unused letter C should have no effect.
            return SimpleNamespace(logits=torch.tensor([[[0., 99., 0., 0.], [90., 0., 1., 77.]]]))

        question = SimpleNamespace(options=["first", "second"], accepted=[True, False], source_index=0)
        loss = acis.inverse_forward(forward, {}, question, [1, 2, 3], "set")
        self.assertAlmostEqual(float(loss), math.log(1 + math.e), places=6)

    def test_fit_only_budget_and_controls(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.json"
            heldout = Path(folder) / "heldout.json"
            heldout.write_text('["excluded"]', encoding="utf-8")
            for dataset, count, steps in [("charades", 575, 144), ("activitynet", 1884, 471)]:
                rows = [dict(source_id=i, video_id=i // 2, video_path=f"{i//2}.mp4",
                             query=f"event {i}", duration=2, span=[i % 2, i % 2 + 1])
                        for i in range(count)]
                path.write_text(json.dumps(rows), encoding="utf-8")
                cli = ["--dataset", dataset, "--fit", str(path), "--audit-only",
                       "--heldout-video-ids", str(heldout), "--require-paper-budget"]
                _, questions, order, audit = acis.prepare_run(acis.parse_args(cli))
                self.assertEqual(audit["updates"], steps)
                self.assertEqual(audit["zero_set_loss"], count % 2)
                self.assertEqual(sorted(order), list(range(count)))
                control = acis.parse_args(cli + ["--lambda-set", "0"])
                _, q2, order2, _ = acis.prepare_run(control)
                self.assertEqual(questions, q2)
                self.assertEqual(order, order2)
            heldout.write_text('[0]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                acis.prepare_run(control)

    def test_macro_query_gradient_with_uninformative_row_and_vtg_control(self):
        import contextlib
        import io
        from unittest.mock import patch

        anchors = [SimpleNamespace(answer="A"), SimpleNamespace(answer="B")]
        questions = [SimpleNamespace(options=["A", "B"], accepted=accepted, source_index=0)
                     for accepted in [(True, False), (True, True)]]
        for lam in (0.0, 0.1):
            args = acis.parse_args(["--fit", "unused", "--dataset", "charades",
                                    "--lambda-set", str(lam), "--audit-only", "--clip-grad", "10"])
            parameter = torch.nn.Parameter(torch.tensor(0.0))
            calls = []

            def inverse(model, inputs, question, ids, objective):
                calls.append(question)
                return acis.inverse_loss(torch.stack([parameter, parameter * 0]), question, objective)

            def encode(*_):
                return {}, {}

            with patch.object(acis, "language_parameters", return_value=[parameter]), \
                    patch.object(acis, "localization_loss", side_effect=lambda *_: parameter + 1), \
                    patch.object(acis, "inverse_forward", side_effect=inverse), \
                    contextlib.redirect_stdout(io.StringIO()):
                history = acis.fit(None, SimpleNamespace(tokenizer=StubTokenizer()),
                                   anchors, questions, [0, 1], args, torch.device("cpu"), encode=encode)
            self.assertEqual(calls, questions)
            self.assertAlmostEqual(history[0]["loss"], 1 + lam * math.log(2) / 2, places=6)
            # The first question contributes -0.5 and the second contributes 0.
            self.assertAlmostEqual(parameter.grad.item(), 1 - lam / 4, places=6)

    def test_guard_against_non_language_updates(self):
        for bad_name, shape in [
            ("base.model.visual.layers.0.q_proj.lora_A.default.weight", (16, 32)),
            ("base.model.language_model.layers.0.q_proj.lora_B.default.weight", (32, 8)),
            ("base.model.language_model.layers.0.q_proj.base_layer.weight", (32, 32)),
        ]:
            param = torch.nn.Parameter(torch.zeros(shape))
            model = SimpleNamespace(named_parameters=lambda: [(bad_name, param)])
            with self.subTest(name=bad_name), self.assertRaises(ValueError):
                acis.language_parameters(model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
