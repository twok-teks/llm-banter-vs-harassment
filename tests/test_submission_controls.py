import unittest

from banter_eval.io import digest
from banter_eval.submission_controls import training_set


class MatchedBaselineTests(unittest.TestCase):
    def test_filter_and_aggregate_before_fitting(self):
        def record(key, text, thread, author, split="train", label="Neutral"):
            return {
                "info_id": key,
                "meta_text": text,
                "info_thread.id": thread,
                "meta_author": author,
                "split": split,
                "annotation_Primary": label,
            }

        panel = [
            {
                "item": digest("panel"),
                "thread": digest("t"),
                "target": "Reply!",
                "parent": "Parent",
            }
        ]
        records = [
            record("panel", "Reply!", "t", "alice", split="test"),
            record("same-user", "another reply", "train", "alice"),
            record("same-thread", "another speaker", "t", "bob"),
            record("repeat-parent", "  paRENT", "train", "bob"),
            record("repeat-target", "reply! ", "train", "bob"),
            record("dev", "validation", "train", "bob", split="dev"),
            record("a", "multi category", "train", "bob"),
            record("a", "multi category", "train", "bob", label="PersonDirectedAbuse"),
            record("b", "other", "train", "[deleted]"),
        ]
        self.assertEqual(
            training_set(records, panel), [["multi category", True], ["other", False]]
        )
