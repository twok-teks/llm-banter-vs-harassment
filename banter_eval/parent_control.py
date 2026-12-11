"""Phi-3 basic CAD prompt with token-length-matched parents from other threads."""

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import public_context as cad
from .io import digest, file_hash, lines, read, rows, save
from .providers import LocalChoice
from .public_ratings import checked_source

SEEDS = (388, 389, 390)


def match_parents(items, lengths):
    """Permute the original parents once per seed without consulting reference labels."""
    texts = [item["parent"].strip().casefold() for item in items]
    used = [set() for _ in items]
    gaps = np.abs(np.subtract.outer(lengths, lengths))
    assignments = []
    for seed in SEEDS:
        # Up to three tokens of jitter gives similarly sized donors a chance to vary.
        cost = gaps + np.random.default_rng(seed).uniform(0, 3, gaps.shape)
        for i, a in enumerate(items):
            for j, b in enumerate(items):
                if (
                    a["thread"] == b["thread"]
                    or texts[j] in used[i]
                    or texts[j] in (texts[i], a["target"].strip().casefold())
                    or len((a["target"] + b["parent"]).encode()) > cad.BYTE_LIMIT
                ):
                    cost[i, j] = np.inf
        targets, donors = linear_sum_assignment(cost)
        if not np.array_equal(targets, np.arange(len(items))):
            raise ValueError("Incomplete donor permutation")
        for i, j in zip(targets, donors, strict=True):
            used[i].add(texts[j])
        assignments.append(donors.tolist())
    return assignments


def main():
    with (
        zipfile.ZipFile(checked_source("cad")) as archive,
        archive.open("data/cad_v1_1.tsv") as f,
    ):
        items, _ = cad.panel(
            csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"), delimiter="\t")
        )
    original = Path(read(Path("results/public-evidence/summary.json"))["cad_run"])
    source = read(original / "manifest.json")
    if source["design"]["panel_hash"] != digest(items):
        raise ValueError("CAD reference panel mismatch")
    controls = (
        Path("results/native/cad-controls")
        / digest(
            [
                file_hash(Path(__file__).with_name("submission_controls.py")),
                source["design"],
            ]
        )[:12]
    )
    prior = []
    for folder in (original, controls):
        records = rows(folder / "phi3.jsonl")
        prior.append(
            {(r["item"], r["view"]): r for r in records if r["prompt"] == "basic"}
        )
    model = LocalChoice(cad.MODELS["phi3"])
    lengths = [
        len(model.tokenizer.encode(i["parent"], add_special_tokens=False))
        for i in items
    ]
    assignments = match_parents(items, lengths)
    design = dict(
        model=cad.MODELS["phi3"],
        prompt="basic",
        panel=digest(items),
        seeds=SEEDS,
        permutations=assignments,
        code=file_hash(Path(__file__)),
        original=str(original),
        original_hashes=[
            file_hash(folder / "phi3.jsonl") for folder in (original, controls)
        ],
    )
    out = Path("results/native/cad-parent-control") / digest(design)[:12]
    out.mkdir(parents=True, exist_ok=True)
    save(out / "design.json", design)
    checkpoint = out / "predictions.jsonl"
    saved = {r["key"]: r for r in rows(checkpoint)} if checkpoint.exists() else {}
    threads = sorted({i["thread"] for i in items})
    # Each item, letter assignment and permutation has equal weight within a condition.
    cms = np.zeros((5, len(threads), 2, 2), dtype=int)
    observed_gaps = []
    for order in (0, 1):
        for i, a in enumerate(items):
            for v, view in enumerate(cad.VIEWS):
                old = prior[order][a["item"], view]
                if (
                    old["positive_code"] != a["positive_code"] ^ order
                    or old["reference"] != a["reference"]
                    or old["thread"] != a["thread"]
                ):
                    raise ValueError("Previously scored item does not match design")
                cms[
                    v, threads.index(a["thread"]), a["reference"], old["prediction"]
                ] += 1
        for repeat, donors in enumerate(assignments):
            for start in range(0, len(items), 8):
                batch = []
                for i in range(start, min(start + 8, len(items))):
                    a, donor = items[i], items[donors[i]]
                    condition = dict(
                        a,
                        parent=donor["parent"],
                        positive_code=a["positive_code"] ^ order,
                    )
                    msg = cad.messages(condition, "basic", "parent_target")
                    key = digest([design["model"], repeat, a["item"], msg])
                    batch.append((i, key, msg, condition["positive_code"]))
                pending = [r for r in batch if r[1] not in saved]
                if pending:
                    outputs = model.batch([r[2] for r in pending])
                    for (i, key, _, code), answer in zip(pending, outputs, strict=True):
                        logits = answer["choice_logits"][:2]
                        if not np.isfinite(logits).all():
                            raise ValueError("Nonfinite model output")
                        saved[key] = dict(
                            key=key,
                            item=items[i]["item"],
                            donor=items[donors[i]]["item"],
                            repeat=repeat,
                            positive_code=code,
                            logits=logits,
                            prediction=int(np.argmax(logits) == code),
                            tokens=answer["input_tokens"],
                        )
                    lines(checkpoint, saved.values())
                for i, key, _, code in batch:
                    a, r = items[i], saved[key]
                    if r["prediction"] != int(np.argmax(r["logits"]) == code):
                        raise ValueError("Invalid saved prediction")
                    cms[
                        2 + repeat,
                        threads.index(a["thread"]),
                        a["reference"],
                        r["prediction"],
                    ] += 1
                    observed_gaps.append(
                        abs(
                            r["tokens"]
                            - prior[order][a["item"], "parent_target"]["input_tokens"]
                        )
                    )
    if len(saved) != len(items) * 2 * len(assignments):
        raise ValueError("Checkpoint coverage differs")
    draws = np.random.default_rng(cad.SEED).integers(
        len(threads), size=(2000, len(threads))
    )
    scores = np.stack(
        [
            cad.metrics(np.concatenate((cm.sum(0)[None], cm[draws].sum(1))))[:, 0]
            for cm in cms
        ]
    )
    unrelated = scores[2:].mean(axis=0)
    contrasts = {
        "real_minus_target": scores[1] - scores[0],
        "unrelated_minus_target": unrelated - scores[0],
        "real_minus_unrelated": scores[1] - unrelated,
    }
    summary = dict(
        n=len(items),
        threads=len(threads),
        new_predictions=len(saved),
        scores=scores[:, 0].tolist(),
        unrelated=float(unrelated[0]),
        absolute_input_token_difference=np.quantile(
            observed_gaps, [0.5, 0.95, 1]
        ).tolist(),
        contrasts={
            k: [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]
            for k, x in contrasts.items()
        },
        bootstrap="Paired target-thread resampling, conditional on three fixed donor permutations",
        predictions_hash=file_hash(checkpoint),
    )
    save(out / "summary.json", summary)
    print(out, summary)


if __name__ == "__main__":
    main()
