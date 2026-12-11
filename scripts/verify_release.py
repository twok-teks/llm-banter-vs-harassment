"""Independently check development exports. Run with python -m scripts.verify_release."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from banter_eval.data import DATA, LABELS, build, validate
from banter_eval.io import digest, file_hash, read, rows, save, utc
from banter_eval.runner import RUNS, plan, run_identity


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cell(record):
    return record["model"], record["prompt"], record["condition"]


def verify_run(cases, config_name):
    cfg = read(Path("configs") / (config_name + ".json"))
    path = RUNS / (cfg["id"] + "-" + run_identity(cases, cfg)[:12])
    manifest = read(path / "manifest.json")
    analysis = path / "analysis-provisional"
    predictions = rows(path / "predictions.jsonl")
    requests, design = plan(cases, cfg)
    if (
        manifest["status"] != "complete"
        or manifest["dataset_hash"] != digest(cases)
        or rows(path / "dataset.jsonl") != cases
        or len(design) != len(predictions)
        or read(analysis / "analysis.json")["prediction_hash"]
        != file_hash(path / "predictions.jsonl")
        or manifest["prediction_hash"] != file_hash(path / "predictions.jsonl")
    ):
        raise ValueError("Manifest, dataset or predictions mismatch")
    references = {r["id"]: r["expectation"] for r in cases}
    groups = defaultdict(list)
    response_ids = {}
    for d, r in zip(design, predictions, strict=True):
        if r["status"] != "ok" or any(r[k] != v for k, v in d.items()):
            raise ValueError("Factorial cell, record provenance or status mismatch")
        if (
            response_ids.setdefault(r["request_id"], r["response_id"])
            != r["response_id"]
        ):
            raise ValueError("Identical request yielded multiple recorded responses")
        groups[cell(r)].append((references[r["example_id"]], r["prediction"]["label"]))
    if response_ids.keys() != requests.keys():
        raise ValueError("Missing or extraneous request")
    metrics = {
        (cell(r), r["metric"]): float(r["value"])
        for r in csv_rows(analysis / "metrics.csv")
        if r["value"]
    }
    counts = {
        (cell(r), r["reference"], r["prediction"]): int(r["n"])
        for r in csv_rows(analysis / "confusion.csv")
    }
    for key, items in groups.items():
        truth, pred = zip(*items)
        np.testing.assert_allclose(
            metrics[key, "accuracy"], accuracy_score(truth, pred)
        )
        np.testing.assert_allclose(
            metrics[key, "macro_f1"],
            f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0),
        )
        np.testing.assert_array_equal(
            confusion_matrix(truth, pred, labels=LABELS),
            [[counts[key, a, b] for b in LABELS] for a in LABELS],
        )
    figures = sorted(p for p in (analysis / "figures").iterdir() if p.is_file())
    if {f.suffix for f in figures} != {".svg", ".png", ".pdf"} or any(
        f.stat().st_size == 0 for f in figures
    ):
        raise ValueError("Missing figure export")
    return dict(
        run=path.as_posix(),
        prediction_hash=file_hash(path / "predictions.jsonl"),
        observations=len(predictions),
        unique_requests=len(requests),
        factorial_cells=len(groups),
        analysis=analysis.as_posix(),
        figures=len(figures),
        reference="provisional",
    )


def main():
    cases = rows(DATA)
    validate(cases)
    if cases != build() or read(DATA.with_suffix(".json"))["hash"] != digest(cases):
        raise ValueError("Dataset rebuild mismatch")
    runs = {name: verify_run(cases, name) for name in ("smoke", "dev", "standalone")}
    native = Path("results/native")
    lr = read(native / "cad-lr/manifest.json")
    predictions = rows(native / "cad-lr/dev_predictions.jsonl")
    matrix = confusion_matrix(
        [r["native_person_directed"] for r in predictions],
        [r["predicted"] for r in predictions],
        labels=[False, True],
    )
    np.testing.assert_array_equal(lr["confusion"], matrix)
    toxic = rows(native / "toxicbert/dev_scores.jsonl")
    if len(toxic) != read(native / "toxicbert/manifest.json")["n"] or not all(
        len(r["native_scores"]) == 6
        and all(0 <= v <= 1 for v in r["native_scores"].values())
        for r in toxic
    ):
        raise ValueError("Unexpected native scores")
    report = dict(
        verified_at=utc(),
        dataset_hash=digest(cases),
        split_counts=dict(Counter(c["split"] for c in cases)),
        runs=runs,
        source_audit="results/source_audit.json",
        native_cad_dev_n=len(predictions),
        native_toxicity_dev_targets=len(toxic),
        human_reference_releases=[
            str(p)
            for p in Path("data/annotations").glob("*/adjudication/*.json")
            if read(p)["status"] == "complete"
        ],
        actual_test_runs=[
            str(p.parent)
            for p in RUNS.glob("*/manifest.json")
            if read(p)["config"]["split"] == "test"
        ],
        planned_heldout_config="configs/test.json",
        method_config="configs/design.json",
        lock_sha256=file_hash(Path("uv.lock")),
    )
    public_summary = Path("results/public-evidence/summary.json")
    if public_summary.is_file():
        report["published_human_evidence"] = {
            "summary": public_summary.as_posix(),
            "sha256": file_hash(public_summary),
            "scope": "Original public annotations for their respective source tasks.",
        }
    save(Path("results/index.json"), report)
    print(
        "Verified",
        sum(r["factorial_cells"] for r in runs.values()),
        "cells. Wrote results/index.json",
    )


if __name__ == "__main__":
    main()
