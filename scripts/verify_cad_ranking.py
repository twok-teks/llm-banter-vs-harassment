"""Check CAD score discrimination and paired baseline differences on the published panel."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from banter_eval import public_context as cad
from banter_eval.evaluate import csv_table
from banter_eval.io import read, rows
from scripts.verify_submission_controls import unique_decisions, verify


def ranking(scores, gold, weights):
    # AUC is the weighted proportion of positive-negative pairs ranked correctly.
    if not np.isfinite(scores).all():
        raise ValueError("Every reply needs a finite score")
    diff = scores[gold, None] - scores[~gold]
    credit = (diff > 0) + 0.5 * (diff == 0)
    pos, neg = weights[:, gold], weights[:, ~gold]
    values = ((pos @ credit) * neg).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))
    np.testing.assert_allclose(
        values[0], roc_auc_score(gold, scores, sample_weight=weights[0])
    )
    return values


def balanced_accuracy(predictions, gold, weights):
    rates = []
    for label in (False, True):
        selected = gold == label
        correct = predictions[selected] == label
        rates.append(
            (weights[:, selected] @ correct) / weights[:, selected].sum(axis=1)
        )
    return np.mean(rates, axis=0)


def contrast(model, prompt, metric, left, right):
    delta = left - right
    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
    return dict(
        model=model,
        prompt=prompt,
        comparison=metric,
        left=left[0],
        right=right[0],
        difference=delta[0],
        lo95=lo,
        hi95=hi,
        paired_draws=len(delta) - 1,
    )


def run(folder):
    verify(folder)
    original = Path(read(folder / "manifest.json")["original"])
    refs = sorted(rows(original / "reference.jsonl"), key=lambda r: r["item"])
    gold = np.array([bool(r["reference"]) for r in refs])
    threads, index = np.unique([r["thread"] for r in refs], return_inverse=True)
    draws = np.random.default_rng(cad.SEED).integers(
        len(threads), size=(2000, len(threads))
    )
    counts = np.stack(
        [np.bincount(draw, minlength=len(threads))[index] for draw in draws]
    )
    weights = np.vstack([np.ones(len(refs)), counts])
    valid = weights[:, gold].sum(1) * weights[:, ~gold].sum(1) > 0
    weights = weights[valid]
    baseline = read(folder / "baseline.json")["predictions"]
    baseline_ba = balanced_accuracy(
        np.array([baseline[r["item"]] for r in refs]), gold, weights
    )
    table = []
    for model in cad.MODELS_USED:
        old, swapped = [
            unique_decisions(p / (model + ".jsonl")) for p in (original, folder)
        ]
        for prompt in cad.PROMPTS:
            auc = {}
            for view in cad.VIEWS:
                margins = []
                predictions = []
                for ref in refs:
                    key = prompt, view, ref["item"]
                    first, second = old[key], swapped[key]
                    scores = []
                    for row in (first, second):
                        if (
                            row["thread"] != ref["thread"]
                            or row["reference"] != ref["reference"]
                        ):
                            raise ValueError("Misaligned decision")
                        code = row["positive_code"]
                        logits = row["ab_logits"]
                        scores.append(logits[code] - logits[1 - code])
                    margins.append(np.mean(scores))
                    predictions.append(first["prediction"])
                auc[view] = ranking(np.array(margins), gold, weights)
                table.append(
                    contrast(
                        model,
                        prompt,
                        f"BA {view} original minus TF-IDF",
                        balanced_accuracy(np.array(predictions), gold, weights),
                        baseline_ba,
                    )
                )
            table.append(
                contrast(
                    model,
                    prompt,
                    "AUROC parent minus target, mean semantic margin",
                    auc["parent_target"],
                    auc["target"],
                )
            )
    output = Path("results/public-evidence/cad-paired-comparisons.csv")
    csv_table(output, table)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    run(parser.parse_args().run_folder)
