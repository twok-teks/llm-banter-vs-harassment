"""Reconstruct the paper's development table using only aggregate counts and Python."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def show(folder):
    cells = defaultdict(dict)
    for r in read_table(folder / "confusion.csv"):
        cell = cells[r["model"], r["prompt"], r["condition"]]
        key = (r["reference"], r["prediction"])
        if key in cell:
            raise ValueError("Duplicate confusion cell")
        cell[key] = int(r["n"])
    behavior = read_table(folder / "behavior.csv")
    print(
        "Model      Prompt   Target  One turn  Three turns  Cue moves   Alias changes"
    )
    for model, prompt in product(("lexical", "tinyllama", "phi3"), ("P1", "P2", "P3")):
        scores = []
        for view in ("none", "short", "full"):
            cm = cells[model, prompt, view]
            labels = {a for a, b in cm}
            if (
                len(labels) != 3
                or set(cm) != set(product(labels, repeat=2))
                or sum(cm.values()) != 120
            ):
                raise ValueError("Expected a complete 120-case confusion matrix")
            f1 = []
            for lab in labels:
                positives = sum(cm[lab, b] + cm[b, lab] for b in labels)
                f1.append(2 * cm[lab, lab] / positives if positives else 0)
            scores.append(sum(f1) / len(f1))
        counts = []
        for test, measure, expected in (
            ("directional", "moved_toward_rate", 25),
            ("invariance", "invariance_failure_rate", 30),
        ):
            matched = [
                r
                for r in behavior
                if (r["model"], r["prompt"], r["condition"], r["test"])
                == (model, prompt, "full", test)
            ]
            n = sum(int(r["n_supported"]) for r in matched)
            if n != expected:
                raise ValueError("Incomplete pair denominator")
            total = sum(int(r["n_supported"]) * float(r[measure]) for r in matched)
            if abs(total - round(total)) > 1e-8:
                raise ValueError("Pair rates inconsistent with counts")
            counts.append(f"{round(total)}/{n}")
        print(
            f"{model:<10} {prompt:<6} {scores[0]:7.3f} {scores[1]:9.3f} {scores[2]:12.3f} {counts[0]:>10} {counts[1]:>15}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?",
        default=Path(__file__).resolve().parents[1] / "results/tables",
    )
    show(parser.parse_args().folder)
