"""Recalculate the reversal and baseline tables from saved per-item decisions."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from banter_eval import public_context as cad
from banter_eval.io import file_hash, read, rows


def unique_decisions(path):
    result = {}
    for r in rows(path):
        key = (r["prompt"], r["view"], r["item"])
        decoded = int(np.argmax(r["ab_logits"]) == r["positive_code"])
        if key in result or decoded != r["prediction"]:
            raise ValueError(f"Duplicate decision or decoding mismatch in {path}")
        result[key] = r
    return result


def verify(folder):
    manifest = read(folder / "manifest.json")
    original = Path(manifest["original"])
    source = read(original / "manifest.json")
    if (
        manifest["status"] != "complete"
        or manifest["panel_hash"] != source["design"]["panel_hash"]
    ):
        raise ValueError("Panel or completion status differs")
    refs = {r["item"]: r["reference"] for r in rows(original / "reference.jsonl")}
    baseline = read(folder / "baseline.json")
    predictions = baseline["predictions"]
    if predictions.keys() != refs.keys() or baseline["n"] != len(refs):
        raise ValueError("Linear baseline scored on a different panel")
    gold = list(refs.values())
    predicted = [predictions[k] for k in refs]
    np.testing.assert_array_equal(
        baseline["confusion"], confusion_matrix(gold, predicted)
    )
    np.testing.assert_allclose(
        baseline["balanced_accuracy"], balanced_accuracy_score(gold, predicted)
    )
    with (folder / "answer_order.csv").open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    lookup = {(r["model"], r["prompt"], r["view"]): r for r in table}
    cells = {(m, p, v) for m in cad.MODELS_USED for p in cad.PROMPTS for v in cad.VIEWS}
    if len(table) != len(cells) or lookup.keys() != cells:
        raise ValueError("Missing or repeated cell")
    for model in cad.MODELS_USED:
        name = model + ".jsonl"
        if file_hash(original / name) != source["result_hashes"][name]:
            raise ValueError("Original result checksum differs")
        old = unique_decisions(original / name)
        new = unique_decisions(folder / name)
        design = {(p, v, k) for p in cad.PROMPTS for v in cad.VIEWS for k in refs}
        if old.keys() != design or new.keys() != design:
            raise ValueError("Mismatched prediction panel")
        for prompt in cad.PROMPTS:
            for view in cad.VIEWS:
                a, b = [], []
                for item, ref in refs.items():
                    key = prompt, view, item
                    first, second = old[key], new[key]
                    if (
                        first["positive_code"] + second["positive_code"] != 1
                        or first["reference"] != ref
                        or second["reference"] != ref
                    ):
                        raise ValueError("Unmatched reference or answer mapping")
                    a.append(first["prediction"])
                    b.append(second["prediction"])
                changed = sum(x != y for x, y in zip(a, b, strict=True))
                row = lookup[model, prompt, view]
                if int(row["n"]) != len(refs) or int(row["flipped"]) != changed:
                    raise ValueError("Change count mismatch")
                np.testing.assert_allclose(
                    [
                        float(row[k])
                        for k in ("flip_rate", "original_ba", "reversed_ba")
                    ],
                    [
                        changed / len(refs),
                        balanced_accuracy_score(gold, a),
                        balanced_accuracy_score(gold, b),
                    ],
                )
    total = len(refs) * len(cells)
    if manifest["swapped_predictions"] != total:
        raise ValueError("Incorrect run size")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(
        f"Verified the matched baseline and {verify(parser.parse_args().run)} recoded predictions."
    )
