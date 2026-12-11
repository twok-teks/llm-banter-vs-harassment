import tempfile
import unittest
from pathlib import Path
from banter_eval.annotation import adjudicate, export, ingest, references
from banter_eval.data import B, H, build
from banter_eval.io import digest, lines, read, rows, save


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cases = build()[:4]
        self.split = self.cases[0]["split"]

    def batch(self, name):
        return export(self.cases, self.split, name, self.root) / "cases.jsonl"

    def submit(self, name, labels):
        path = self.batch(name)
        batch = rows(path)
        for r in batch:
            r["label"] = labels.get(r["target"]["text"], B)
        if name == "r2":
            batch[0]["label"] = H
        lines(path, batch)
        return Path(ingest(self.cases, self.split, name, path, self.root)["path"])

    def test_blinding_and_missing(self):
        a, b = [rows(self.batch(n)) for n in ("r1", "r2")]
        self.assertFalse(set(r["case_id"] for r in a) & set(r["case_id"] for r in b))
        self.assertNotIn("expectation", a[0])
        self.assertNotIn("group", a[0])
        self.assertEqual(
            4,
            ingest(self.cases, self.split, "r1", self.batch("r1"), self.root)[
                "missing"
            ],
        )

    def test_invalid_judgment_and_edited_transcript(self):
        path = self.batch("reader")
        r = rows(path)[0]
        for extra in [
            dict(label="neutral"),
            dict(label=B, evidence_turn_ids=["T12"]),
            dict(label=B, confidence=2),
            dict(label=B, cues={"unknown": True}),
            dict(label=B, history=[]),
        ]:
            lines(path, [dict(r, **extra)])
            with self.assertRaises(ValueError):
                ingest(self.cases, self.split, "reader", path, self.root)

    def test_disagreement_and_release(self):
        files = [self.submit(n, {}) for n in ("r1", "r2")]
        result = adjudicate(self.cases, self.split, files, root=self.root)
        self.assertEqual(1, result["pending"])
        self.assertEqual(0.75, result["agreement"][0]["raw"])
        doc = read(Path(result["path"]))
        with self.assertRaises(ValueError):
            references(self.cases, self.split, Path(result["path"]))
        dec = self.root / "resolved.jsonl"
        lines(
            dec,
            [
                dict(
                    id=doc["pending"][0]["id"],
                    label=H,
                    adjudicator="reviewer",
                    reason="fixture resolution",
                    evidence_turn_ids=["T4"],
                )
            ],
        )
        final = adjudicate(self.cases, self.split, files, dec, self.root)
        refs = references(self.cases, self.split, Path(final["path"]))
        self.assertEqual(4, len(refs))
        self.assertEqual(1, sum(s == "human_adjudicated" for label, s in refs.values()))
        with self.assertRaises(ValueError):
            adjudicate(self.cases, self.split, [files[0], files[0]], root=self.root)

    def test_relocated_judgments_cannot_count_as_another_reader(self):
        original = self.submit("r1", {})
        copy = original.parent.parent / "r2" / original.name
        lines(copy, rows(original))
        with self.assertRaisesRegex(ValueError, "annotator"):
            adjudicate(self.cases, self.split, [original, copy], root=self.root)

    def test_release_checks_the_votes_behind_consensus(self):
        files = [self.submit(name, {}) for name in ("r1", "r3")]
        path = Path(adjudicate(self.cases, self.split, files, root=self.root)["path"])
        for change in ("duplicate voter", "incorrect consensus", "duplicate case"):
            doc = read(path)
            case = doc["labels"][0]
            if change == "duplicate voter":
                case["votes"][1] = case["votes"][0]
            elif change == "incorrect consensus":
                case["label"] = H
            else:
                doc["labels"].append(case)
            invalid = path.with_name(digest(doc)[:16] + ".json")
            save(invalid, doc)
            with self.subTest(change=change), self.assertRaises(ValueError):
                references(self.cases, self.split, invalid)
