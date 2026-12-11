import csv
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from banter_eval.annotation import export, ingest, adjudicate
from banter_eval.data import build
from banter_eval.evaluate import evaluate
from banter_eval.io import rows, lines, read
from banter_eval.runner import run


class ResearchControls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.cases = build()
        self.cfg = dict(
            id="research-test",
            models=["mock"],
            split="dev",
            prompts=["P1"],
            conditions=["none", "full"],
            seed=388,
            max_groups=3,
            batch_size=4,
            bootstrap=50,
        )

    def test_reference_ceiling_and_pair_visibility(self):
        out = run(self.cases, self.cfg, root=self.base)
        folder = Path(evaluate(Path(out["run"]), self.cases))
        with (folder / "identifiability.csv").open() as f:
            stats = {r["condition"]: r for r in csv.DictReader(f)}
        self.assertGreater(int(stats["none"]["affected_examples"]), 0)
        self.assertEqual(0, int(stats["full"]["affected_examples"]))
        self.assertLess(
            float(stats["none"]["empirical_deterministic_accuracy_ceiling"]), 1
        )
        pairs = rows(folder / "pairs.jsonl")
        self.assertTrue(
            all(r["intervention_visible"] == (r["condition"] == "full") for r in pairs)
        )
        self.assertTrue(all(not r["changed"] for r in pairs))

    def test_holdout_guard_applies_to_library_and_dry_run(self):
        cfg = dict(self.cfg, split="test")
        self.assertGreater(run(self.cases, cfg, dry=True)["observations"], 0)
        with self.assertRaises(ValueError):
            run(self.cases, cfg, root=self.base)
        with self.assertRaises(ValueError):
            run(self.cases, dict(self.cfg, models=["tfidf"]), root=self.base)

    def test_linear_from_imported_train_only_fixture(self):
        annotations = self.base / "annotation"
        judgments = []
        for name in ["fixture_a", "fixture_b"]:
            path = export(self.cases, "train", name, annotations) / "cases.jsonl"
            data = rows(path)
            # Fixture votes exercise data plumbing only, and live entirely in the test directory.
            for r in data:
                r["label"] = next(
                    c["expectation"]
                    for c in self.cases
                    if (c["history"], c["target"]) == (r["history"], r["target"])
                )
            lines(path, data)
            judgments.append(
                Path(ingest(self.cases, "train", name, path, annotations)["path"])
            )
        release = adjudicate(self.cases, "train", judgments, root=annotations)["path"]
        cfg = dict(self.cfg, models=["tfidf"], training_release=release)
        info = run(self.cases, cfg, root=self.base)
        self.assertEqual("complete", info["status"])
        self.assertTrue(
            all(
                r["revision"].startswith("1-")
                for r in rows(Path(info["run"]) / "predictions.jsonl")
            )
        )
        with self.assertRaises(ValueError):
            run(self.cases, dict(cfg, split="train"), root=self.base)

    def test_heldout_scoring_uses_the_human_release(self):
        # Temporary fixture covers the complete workflow without scoring the real test split.
        cases = [dict(c, split="test") for c in self.cases[:4]]
        root = self.base / "annotations"
        files = []
        for name in ("fixture_a", "fixture_b"):
            path = export(cases, "test", name, root) / "cases.jsonl"
            lines(path, [dict(row, label="HARASSMENT") for row in rows(path)])
            files.append(Path(ingest(cases, "test", name, path, root)["path"]))
        release = Path(adjudicate(cases, "test", files, root=root)["path"])
        cfg = dict(self.cfg, split="test")
        folder = Path(run(cases, cfg, root=self.base, annotations=release)["run"])
        with self.assertRaisesRegex(ValueError, "--annotations"):
            evaluate(folder, cases)
        analysis = Path(evaluate(folder, cases, release))
        self.assertEqual("human", read(analysis / "analysis.json")["reference_set"])
        with patch("banter_eval.evaluate.BASE", root):
            self.assertEqual(str(analysis), evaluate(folder, cases))
        self.assertFalse((folder / "analysis-provisional").exists())
