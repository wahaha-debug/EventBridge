"""Offline checks of ACIS fit-split parsing and inverse questions."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server_patch" / "train"))
from acis_data import build_questions, load_anchors, parse_anchors


def example(i, query=None, span=(0, 10), video="v"):
    return dict(source_id=str(i), video_id=video, video_path=f"{video}.mp4",
                duration=30.0, query=query or f"event {i}", span=list(span), split="fit")


class AcisDataTest(unittest.TestCase):
    def test_json_and_sft_jsonl(self):
        row = example(1)
        row["videos"] = [row.pop("video_path")]
        row["gt_span"] = row.pop("span")
        del row["query"]
        row["messages"] = [
            {"role": "user", "content": "<video>\nLocate the event: Open the door."},
            {"role": "assistant", "content": "0.0 to 10.0 seconds."},
        ]
        other = dict(example(2), prompt="<video>Locate event 2", answer=" 0 to 10 seconds.")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.json"
            path.write_text(json.dumps([row, other]), encoding="utf-8-sig")
            anchors = load_anchors(path)
            path.write_text("\n".join(map(json.dumps, [row, other])), encoding="utf-8")
            self.assertEqual(load_anchors(path), anchors)
        self.assertEqual(anchors[0].query, "Open the door.")
        self.assertEqual(anchors[0].prompt, "Locate the event: Open the door.")
        self.assertEqual(anchors[0].answer, "0.0 to 10.0 seconds.")
        self.assertEqual(anchors[1].prompt, "Locate event 2")
        self.assertEqual(anchors[1].answer, " 0 to 10 seconds.")
        question = build_questions(anchors)[0]
        self.assertNotIn("<video>", question.prompt)
        self.assertNotIn("0.0 to 10.0 seconds.", question.prompt)

    def test_same_video_group_max_and_threshold(self):
        rows = [example("a", "Wash dishes"),
                example("b", "Dry the dishes.", span=(15, 17)),
                example("c", "DRY  the\tdishes...", span=(0, 7)),
                example("d", "Walk away", span=(10, 11)),
                example("e", "Different video", video="other")]
        questions = build_questions(parse_anchors(rows))
        self.assertEqual(len(questions), 5)
        q = questions[0]
        self.assertEqual(q.options[q.source_index], "Wash dishes")
        self.assertEqual(dict(zip(q.options, q.scores)),
                         {"Wash dishes": 1.0, "Dry the dishes.": 0.7, "Walk away": 0})
        self.assertTrue(q.accepted[q.options.index("Dry the dishes.")])
        self.assertFalse(q.accepted[q.options.index("Walk away")])
        self.assertEqual(questions[-1].accepted, (True,))
        self.assertEqual(questions[-1].options, ("Different video",))
        self.assertEqual(questions[2].options[questions[2].source_index], "Dry the dishes.")

    def test_unrounded_intervals_and_all_compatible(self):
        anchors = parse_anchors([example(1, span=(0, 10.04)), example(2, span=(0, 7))])
        q = build_questions(anchors)[0]
        self.assertIn("[0.0, 10.0]", q.prompt)
        self.assertEqual(sum(q.accepted), 1)
        self.assertEqual(min(q.scores), 7 / 10.04)
        relaxed = build_questions(anchors, tau=0.69)
        self.assertEqual(len(relaxed), 2)
        self.assertTrue(all(all(q.accepted) for q in relaxed))

    def test_order_cap_and_source_retention(self):
        anchors = parse_anchors([example(i) for i in range(35)])
        questions = build_questions(anchors, seed=12)
        reversed_questions = build_questions(reversed(anchors), seed=12)
        self.assertEqual(questions, list(reversed(reversed_questions)))
        self.assertNotEqual(questions[0].options, build_questions(anchors, seed=13)[0].options)
        for anchor, q in zip(anchors, questions):
            self.assertEqual(len(set(q.options)), 26)
            self.assertEqual(q.options[q.source_index], anchor.query)
            self.assertTrue(q.accepted[q.source_index])
            self.assertIn("\nZ. ", q.prompt)
        changed = parse_anchors([example(i, span=(i % 10, 12)) for i in range(35)])
        self.assertEqual([q.options for q in questions],
                         [q.options for q in build_questions(changed, seed=12)])

    def test_reject_invalid_anchors(self):
        row = example(1)
        for edit in (dict(split="val"), dict(split="test"), dict(duration=float("nan")),
                     dict(duration=float("inf")), dict(video_path=""), dict(query="..."),
                     dict(span=[0, float("nan")]), dict(span=[1, 1]), dict(span=[-1, 2]),
                     dict(span=[0, 31]), dict(span=[3, 1]), dict(messages=[])):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                parse_anchors([dict(row, **edit)])
        with self.assertRaisesRegex(ValueError, "duplicate source_id"):
            parse_anchors([row, dict(row, source_id=1)])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            parse_anchors([row, dict(example(2), video_path="another.mp4")])
        with self.assertRaisesRegex(ValueError, "empty"):
            parse_anchors([])
        for tau in (-1, 1.1, float("nan")):
            with self.assertRaisesRegex(ValueError, "tau"):
                build_questions(parse_anchors([row]), tau=tau)


if __name__ == "__main__":
    unittest.main(verbosity=2)
