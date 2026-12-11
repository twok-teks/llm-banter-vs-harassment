"""Verify the donor assignments, matched decisions and paired intervals without model inference."""

import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from banter_eval import public_context as cad
from banter_eval.io import digest, file_hash, read, rows
from banter_eval.public_ratings import checked_source


def verify(folder):
    design, summary = [read(folder / f) for f in ("design.json", "summary.json")]
    with (
        zipfile.ZipFile(checked_source("cad")) as archive,
        archive.open("data/cad_v1_1.tsv") as stream,
    ):
        items, _ = cad.panel(
            csv.DictReader(
                io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t"
            )
        )
    assert digest(items) == design["panel"]
    assert file_hash(folder / "predictions.jsonl") == summary["predictions_hash"]
    original = Path(design["original"])
    reverse = (
        Path("results/native/cad-controls")
        / digest(
            [
                file_hash(Path(cad.__file__).with_name("submission_controls.py")),
                read(original / "manifest.json")["design"],
            ]
        )[:12]
    )
    panel = [r["item"] for r in items]
    gold = np.array([r["reference"] for r in items])
    groups = np.array([r["thread"] for r in items])
    conditions = []
    prior = []
    for idx, path in enumerate((original, reverse)):
        path = path / "phi3.jsonl"
        assert file_hash(path) == design["original_hashes"][idx]
        prior.append(
            {(r["view"], r["item"]): r for r in rows(path) if r["prompt"] == "basic"}
        )
    for view in cad.VIEWS:
        conditions.append(
            np.array([[p[view, k]["prediction"] for k in panel] for p in prior])
        )
    predictions = rows(folder / "predictions.jsonl")
    new = {(r["repeat"], r["item"], r["positive_code"]): r for r in predictions}
    assert len(new) == len(predictions) == summary["new_predictions"] == 6 * len(panel)
    gaps = []
    seen = [set() for _ in items]
    for perm, donors in enumerate(design["permutations"]):
        assert sorted(donors) == list(range(len(items)))
        votes = np.empty((2, len(items)), dtype=int)
        for i, j in enumerate(donors):
            a, b = items[i], items[j]
            parent = b["parent"].strip().casefold()
            assert a["thread"] != b["thread"] and parent not in seen[i]
            assert parent not in (
                a["target"].strip().casefold(),
                a["parent"].strip().casefold(),
            )
            assert len((a["target"] + b["parent"]).encode()) <= cad.BYTE_LIMIT
            seen[i].add(parent)
            for order in (0, 1):
                code = a["positive_code"] ^ order
                r = new[perm, a["item"], code]
                assert r["donor"] == b["item"]
                msg = cad.messages(
                    dict(a, parent=b["parent"], positive_code=code),
                    "basic",
                    "parent_target",
                )
                assert r["key"] == digest([design["model"], perm, a["item"], msg])
                votes[order, i] = int(np.argmax(r["logits"]) == code)
                assert votes[order, i] == r["prediction"]
                gaps.append(
                    abs(
                        r["tokens"]
                        - prior[order]["parent_target", a["item"]]["input_tokens"]
                    )
                )
        conditions.append(votes)
    point = [
        np.mean([balanced_accuracy_score(gold, v) for v in pair]) for pair in conditions
    ]
    np.testing.assert_allclose(point, summary["scores"])
    np.testing.assert_allclose(
        np.quantile(gaps, [0.5, 0.95, 1]), summary["absolute_input_token_difference"]
    )
    # Separate implementation: bootstrap multiplicities become per-item weights.
    unique, idx = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(cad.SEED).integers(
        len(unique), size=(2000, len(unique))
    )
    weights = np.stack([np.bincount(row, minlength=len(unique))[idx] for row in draws])
    acc = []
    for pair in conditions:
        correct = (pair == gold).mean(axis=0)
        recalls = [
            (weights[:, gold == c] @ correct[gold == c]) / weights[:, gold == c].sum(1)
            for c in (0, 1)
        ]
        acc.append(np.mean(recalls, axis=0))
    target, real = acc[:2]
    other = np.mean(acc[2:], axis=0)
    for key, values in (
        ("real_minus_target", real - target),
        ("unrelated_minus_target", other - target),
        ("real_minus_unrelated", real - other),
    ):
        np.testing.assert_allclose(
            np.quantile(values, [0.025, 0.975]),
            summary["contrasts"][key][1:],
            atol=1e-12,
        )
    print(
        "Verified",
        len(new),
        "decisions, all donor matches, five scores and three paired intervals.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
