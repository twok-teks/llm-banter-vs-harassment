"""Matched CAD baseline and exploratory reversal of the two response options."""

import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline

from . import public_context as cad
from .evaluate import csv_table
from .io import digest, file_hash, read, rows, save
from .public_ratings import checked_source
from .sources import missing


def training_set(records, items):
    blocked_threads = {r["thread"] for r in items}
    blocked_text = {
        r[k].strip().casefold() for r in items for k in ("target", "parent")
    }
    test_ids = {r["item"] for r in items}
    blocked_authors = {
        r["meta_author"]
        for r in records
        if r["split"] == "test"
        and digest(r["info_id"]) in test_ids
        and not missing(r["meta_author"])
    }
    examples = {}
    for row in records:
        text = row["meta_text"]
        if (
            row["split"] != "train"
            or missing(text)
            or digest(row["info_thread.id"]) in blocked_threads
            or text.strip().casefold() in blocked_text
            or row["meta_author"] in blocked_authors
        ):
            continue
        sample = examples.setdefault(row["info_id"], [text, False])
        if sample[0] != text:
            raise ValueError("Duplicate utterance with differing text")
        sample[1] |= row["annotation_Primary"] == cad.LABEL
    return list(examples.values())


def main():
    with (
        zipfile.ZipFile(checked_source("cad")) as z,
        z.open("data/cad_v1_1.tsv") as stream,
    ):
        records = list(
            csv.DictReader(
                io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t"
            )
        )
    items, _ = cad.panel(records)
    source = Path(read(Path("results/public-evidence/summary.json"))["cad_run"])
    manifest = read(source / "manifest.json")
    if manifest["design"]["panel_hash"] != digest(items):
        raise ValueError("CAD panel changed")
    train = training_set(records, items)
    x, y = zip(*train)
    model = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True
        ),
        LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=cad.SEED
        ),
    )
    model.fit(x, y)
    predicted = model.predict([r["target"] for r in items])
    gold = [r["reference"] for r in items]
    folder = (
        Path("results/native/cad-controls")
        / digest([file_hash(Path(__file__)), manifest["design"]])[:12]
    )
    folder.mkdir(parents=True, exist_ok=True)
    save(
        folder / "baseline.json",
        dict(
            train_n=len(train),
            train_positive=sum(y),
            n=len(gold),
            labels=["other", "person_directed"],
            confusion=confusion_matrix(gold, predicted).tolist(),
            balanced_accuracy=balanced_accuracy_score(gold, predicted),
            train_hash=digest(train),
            predictions={
                r["item"]: int(p) for r, p in zip(items, predicted, strict=True)
            },
        ),
    )
    swapped = [dict(r, positive_code=1 - r["positive_code"]) for r in items]
    table = []
    for name in cad.MODELS_USED:
        if (
            file_hash(source / (name + ".jsonl"))
            != manifest["result_hashes"][name + ".jsonl"]
        ):
            raise ValueError("Original predictions differ from manifest")

        def key(r):
            return r["item"], r["prompt"], r["view"]

        original = {key(r): r for r in rows(source / (name + ".jsonl"))}
        groups = defaultdict(list)
        for new in cad.infer(swapped, name, folder):
            old = original[key(new)]
            if (
                new["positive_code"] == old["positive_code"]
                or new["reference"] != old["reference"]
            ):
                raise ValueError("Answer-code reversal failed")
            groups[new["prompt"], new["view"]].append((old, new))
        for (prompt, view), pairs in groups.items():
            refs = [a["reference"] for a, b in pairs]
            a, b = [np.array([pair[i]["prediction"] for pair in pairs]) for i in (0, 1)]
            table.append(
                dict(
                    model=name,
                    prompt=prompt,
                    view=view,
                    n=len(a),
                    flipped=int((a != b).sum()),
                    flip_rate=(a != b).mean(),
                    original_ba=balanced_accuracy_score(refs, a),
                    reversed_ba=balanced_accuracy_score(refs, b),
                )
            )
    csv_table(folder / "answer_order.csv", table)
    save(
        folder / "manifest.json",
        dict(
            original=str(source),
            panel_hash=digest(items),
            revision={n: cad.MODELS[n] for n in cad.MODELS_USED},
            status="complete",
            swapped_predictions=sum(r["n"] for r in table),
            code=file_hash(Path(__file__)),
        ),
    )
    print(folder)


if __name__ == "__main__":
    main()
