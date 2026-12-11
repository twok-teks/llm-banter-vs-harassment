import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from banter_eval import friendly_intent as csc
from banter_eval import public_context as cad
from banter_eval.public_ratings import agreement


class PublicEvidenceTests(unittest.TestCase):
    def test_cad_parent_and_multilabel_collapse(self):
        def row(key, parent, label, thread="1", split="test"):
            return dict(
                info_id=key,
                meta_text="text " + key,
                annotation_Primary=label,
                split=split,
                **{"info_thread.id": thread, "info_id.parent": parent},
            )

        records = [
            row("p", "NA", "Neutral"),
            row("n", "p", "IdentityDirectedAbuse"),
            row("a", "p", "Neutral"),
            row("a", "p", "PersonDirectedAbuse"),
            row("b", "p", "Neutral", "wrong"),
            row("t", "p", "PersonDirectedAbuse", split="train"),
        ]
        panel, flow = cad.panel(records)
        self.assertEqual(flow["eligible_by_class"], [1, 1])
        self.assertEqual(
            {r["target"]: r["reference"] for r in panel}, {"text n": 0, "text a": 1}
        )
        for r in panel:
            a, b = [cad.messages(r, "basic", view) for view in cad.VIEWS]
            self.assertEqual(a[0], b[0])
            self.assertEqual(json.loads(a[1]["content"]), {"target": r["target"]})
            self.assertEqual(
                json.loads(b[1]["content"]), {"parent": "text p", "target": r["target"]}
            )

    def test_binary_metrics_denominators(self):
        # Reference rows: other, person-directed. Prediction columns follow the same order.
        np.testing.assert_allclose(
            cad.metrics(np.array([[[8, 2], [3, 1]]])), [[0.525, 0.25, 0.2]]
        )

    def test_rater_repetitions_are_not_independent(self):
        def row(person, level, conversation):
            return dict(
                annotator_id=person,
                bot="bot",
                conv_id=conversation,
                prev_agent="",
                prev_user="",
                agent="?",
                user="answer",
                **{f"is_abuse.{v}": str(int(v == level)) for v in [-3, -2, -1, 0, 1]},
            )

        records = [
            row("a", 1, 1),
            row("a", 1, 1),
            row("b", 1, 1),
            row("a", 1, 2),
            row("a", 0, 2),
            row("b", 0, 2),
            row("c", -1, 2),
        ]
        pairs, stats = agreement(records)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(stats["conflicting_repeat_item_raters_excluded"], 1)
        self.assertEqual(stats["pooled_exact_agreement"], 0.5)

    def test_csc_preserves_speaker_and_observers(self):
        row = dict(
            global_context_name="1",
            global_speaker="a",
            global_evaluator="r1",
            response_text="response",
            context_text="situation",
            interlocutor_relationship="best_friend",
            intentions_by_speaker="['mock_friendly','clever']",
            intentions_by_evaluator="['direct']",
        )
        second = dict(
            row, global_evaluator="r2", intentions_by_evaluator="['mock_friendly']"
        )
        (item,) = csc.collapse([row, second])
        self.assertEqual(
            (item["reference"], item["observer_positive"], item["observers"]),
            (True, 1, 2),
        )
        labels, views = zip(*(csc.render(item, v) for v in csc.VIEWS))
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(json.loads(views[0][1]["content"]), {"target": "response"})
        self.assertEqual(
            json.loads(views[1][1]["content"]),
            {"target": "response", "situation": "situation"},
        )
        with self.assertRaises(ValueError):
            csc.collapse([row, row])
        with self.assertRaises(ValueError):
            csc.selected("['invented']")

    def test_csc_checkpoints_resume_without_model(self):
        class Fake:
            def batch(self, messages):
                return [
                    dict(choice_logits=[2, 1, 3], input_tokens=3, response_id="fixture")
                    for _ in messages
                ]

        item = dict(item="1", reference=True, text="hi", situation="test")
        with tempfile.TemporaryDirectory() as dest:
            with patch.object(csc, "LocalChoice", return_value=Fake()):
                output = csc.infer([item], "tinyllama", Path(dest))
            self.assertTrue(
                all(r["prediction"] == (r["positive_code"] == 0) for r in output)
            )
            with patch.object(csc, "LocalChoice", side_effect=AssertionError):
                self.assertEqual(output, csc.infer([item], "tinyllama", Path(dest)))
