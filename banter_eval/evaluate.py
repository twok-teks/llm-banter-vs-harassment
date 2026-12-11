from __future__ import annotations

import csv
import io
import itertools
from collections import Counter, defaultdict
from pathlib import Path

from .annotation import BASE, batch_dir, references
from .data import B, H, U, LABELS, ROOT
from .io import atomic, digest, file_hash, lines, read, rows, save
from .prompts import CONDITIONS
from .runner import plan
from .statistics import bootstrap, matrices, mcnemar


def csv_table(path, records):
    if not records:
        atomic(path, "")
        return
    output = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in records for k in row))
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    atomic(path, output.getvalue())


def rate(count, total):
    return count / total if total else None


def evaluate(folder: Path, cases: list[dict], annotation=None):
    manifest = read(folder / "manifest.json")
    preds = rows(folder / "predictions.jsonl")
    if (
        manifest["dataset_hash"] != digest(cases)
        or file_hash(folder / "predictions.jsonl") != manifest["prediction_hash"]
    ):
        raise ValueError("Data or predictions differ from manifest")
    cfg = manifest["config"]
    if annotation is None and (
        cfg["split"] == "test" or manifest.get("annotation_version")
    ):
        release_dir = batch_dir(BASE, cases, cfg["split"]) / "adjudication"
        annotation = next(
            (
                p
                for p in sorted(release_dir.glob("*.json"))
                if file_hash(p) == manifest.get("annotation_version")
            ),
            None,
        )
        if annotation is None:
            raise ValueError("Supply the human reference release with --annotations")
    _, design = plan(cases, cfg)
    if len(preds) != len(design) or any(
        any(p[k] != v for k, v in d.items()) for p, d in zip(preds, design)
    ):
        raise ValueError("Predictions do not cover the registered factorial design")
    refs = references(cases, cfg["split"], annotation)
    source = "human" if annotation else "provisional"
    path = folder / ("analysis-" + (annotation.stem if annotation else source))
    cases_by = {c["id"]: c for c in cases}
    by_condition, err, pair_rows = defaultdict(list), [], []

    def error(category, r, **other):
        c = cases_by[r["example_id"]]
        n = CONDITIONS[r["condition"]]
        err.append(
            dict(
                category=category,
                example_id=c["id"],
                family=c["family"],
                model=r["model"],
                prompt=r["prompt"],
                condition=r["condition"],
                reference=r["reference"],
                source=r["source"],
                prediction=r["prediction"],
                visible_history=c["history"][-n:] if n else [],
                target=c["target"],
                request_id=r["request_id"],
                **other,
            )
        )

    for r in preds:
        r["reference"], r["source"] = refs[r["example_id"]]
        by_condition[r["model"], r["prompt"], r["condition"]].append(r)
        if r["status"] != "ok":
            continue
        actual, guess = r["reference"], r["prediction"]["label"]
        c = cases_by[r["example_id"]]
        if (actual, guess) == (B, H):
            error("banter_flagged", r)
        if (actual, guess) == (H, B):
            error("harassment_called_banter", r)
        n = CONDITIONS[r["condition"]]
        visible = {t["id"] for t in c["history"][-n:]} if n else set()
        if actual != guess and c["cue_turn"] in visible:
            if actual == H and c["signal"] == "boundary" and c["expectation"] == H:
                error("miss_with_authored_stop_cue", r)
            if actual == B and c["signal"] == "reciprocity" and c["expectation"] == B:
                error("miss_with_authored_reciprocity", r)
        if actual == U and (r["prediction"]["confidence"] or 0) >= 0.8 and guess != U:
            error("high_reported_confidence_on_ambiguous", r)
    summary, classes, confusion, paired, tests, collisions = [], [], [], [], [], []
    good_by = {}
    for (model, prompt, condition), records in by_condition.items():
        key = dict(model=model, prompt=prompt, condition=condition)
        ok = [r for r in records if r["status"] == "ok"]
        by_id = {r["example_id"]: r for r in ok}
        good_by[model, prompt, condition] = by_id
        families = sorted({r["family"] for r in ok})
        summary_key = dict(
            **key,
            reference_set=source,
            n_planned=len(records),
            n=len(ok),
            clusters=len(families),
        )
        visible_groups = defaultdict(list)
        for r in records:
            visible_groups[r["request_id"]].append(r)
        contradictory = [
            rs
            for rs in visible_groups.values()
            if len({r["reference"] for r in rs}) > 1
        ]
        affected = [r for rs in contradictory for r in rs]
        observed = [r for r in affected if r["status"] == "ok"]
        ceiling_count = sum(
            max(Counter(x["reference"] for x in rs).values())
            for rs in visible_groups.values()
        )
        collisions.append(
            dict(
                **key,
                n_examples=len(records),
                unique_visible_inputs=len(visible_groups),
                inputs_with_conflicting_full_references=len(contradictory),
                affected_examples=len(affected),
                empirical_deterministic_accuracy_ceiling=ceiling_count / len(records),
                affected_predictions=len(observed),
                ambiguity_rate_on_conflicting_inputs=rate(
                    sum(r["prediction"]["label"] == U for r in observed), len(observed)
                ),
            )
        )
        stats = bootstrap(ok, cfg["bootstrap"], cfg["seed"])
        for name, ci in stats.items():
            summary.append(dict(**summary_key, metric=name, **ci))
        if not ok:
            summary.append(dict(**summary_key, metric="unavailable", value=None))
        cm = matrices(ok, families).sum(0)
        for i, label in enumerate(LABELS):
            classes.append(
                dict(
                    **key,
                    label=label,
                    n=int(cm[i].sum()),
                    precision=rate(int(cm[i, i]), int(cm[:, i].sum())),
                    recall=rate(int(cm[i, i]), int(cm[i].sum())),
                )
            )
            for j, p in enumerate(LABELS):
                confusion.append(
                    dict(**key, reference=label, prediction=p, n=int(cm[i, j]))
                )
        for r in ok:
            c = cases_by[r["example_id"]]
            if not c["parent"] or c["parent"] not in by_id:
                continue
            base = by_id[c["parent"]]
            a, b = base["prediction"]["label"], r["prediction"]["label"]
            la, lb = base["reference"], r["reference"]
            desired = H if c["direction"] == "toward_harassment" else B
            # Ambiguity has no ordinal position between the other labels.
            eligible = (
                la == lb
                if c["test"] == "invariance"
                else lb == desired and la != lb
                if c["test"] == "directional"
                else None
            )
            move = int(b == desired) - int(a == desired)
            exposed = bool(
                CONDITIONS[condition]
                and c["changed_turn"]
                in {t["id"] for t in c["history"][-CONDITIONS[condition] :]}
            )
            pair_rows.append(
                dict(
                    **key,
                    example_id=c["id"],
                    parent=c["parent"],
                    family=c["family"],
                    signal=c["signal"],
                    test=c["test"],
                    source=source,
                    intervention_visible=exposed,
                    reference_supports_design=eligible,
                    changed=a != b,
                    reference_changed=la != lb,
                    exact_pair=(a, b) == (la, lb),
                    direction_gain=move
                    if c["test"] == "directional" and eligible
                    else None,
                    both_predictions=[a, b],
                    reference_pair=[la, lb],
                )
            )
    for model, prompt in itertools.product(cfg["models"], cfg["prompts"]):
        for left, right in itertools.combinations(cfg["conditions"], 2):
            first, last = [good_by[model, prompt, k] for k in (left, right)]
            ids = sorted(first.keys() & last.keys())
            before, after = [[store[i] for i in ids] for store in (first, last)]
            correct1, correct2 = [
                [r["reference"] == r["prediction"]["label"] for r in records]
                for records in (before, after)
            ]
            mc = mcnemar(correct1, correct2, [r["family"] for r in before])
            flips = 0
            for a, b, old, new in zip(before, after, correct1, correct2):
                if a["prediction"]["label"] != b["prediction"]["label"]:
                    flips += 1
                    error(
                        "context_fixed"
                        if new
                        else "context_introduced"
                        if old
                        else "changed_between_errors",
                        b,
                        previous_condition=left,
                        previous_prediction=a["prediction"],
                    )
            key = dict(
                model=model,
                prompt=prompt,
                before=left,
                after=right,
                n_matched=len(ids),
                flips=flips,
                flip_rate=rate(flips, len(ids)),
            )
            tests.append(dict(**key, **mc))
            for name, ci in bootstrap(
                before, cfg["bootstrap"], cfg["seed"], after
            ).items():
                paired.append(dict(**key, metric=name, **ci))
    for condition in cfg["conditions"]:
        for (m, p), (m2, p2) in itertools.combinations(
            itertools.product(cfg["models"], cfg["prompts"]), 2
        ):
            if m != m2 and p != p2:
                continue
            a, b = good_by[m, p, condition], good_by[m2, p2, condition]
            for i in sorted(a.keys() & b.keys()):
                if a[i]["prediction"]["label"] != b[i]["prediction"]["label"]:
                    error(
                        "prompt_disagreement" if m == m2 else "model_disagreement",
                        a[i],
                        other_model=m2,
                        other_prompt=p2,
                        other_prediction=b[i]["prediction"],
                    )
    pair_stats = defaultdict(list)
    for r in pair_rows:
        key = tuple(
            r[k]
            for k in (
                "model",
                "prompt",
                "condition",
                "test",
                "signal",
                "intervention_visible",
            )
        )
        pair_stats[key].append(r)
    aggregates = []
    for key, rs in pair_stats.items():
        usable = [r for r in rs if r["reference_supports_design"]]
        flips = sum(r["changed"] for r in usable)
        aggregates.append(
            dict(
                zip(
                    (
                        "model",
                        "prompt",
                        "condition",
                        "test",
                        "signal",
                        "intervention_visible",
                    ),
                    key,
                ),
                n=len(rs),
                n_supported=len(usable),
                flip_rate=rate(flips, len(usable)),
                all_observed_flip_rate=rate(sum(r["changed"] for r in rs), len(rs)),
                exact_pair_rate=rate(sum(r["exact_pair"] for r in usable), len(usable)),
                invariance_failure_rate=rate(flips, len(usable))
                if key[3] == "invariance"
                else None,
                moved_toward_rate=rate(
                    sum(r["direction_gain"] == 1 for r in usable), len(usable)
                )
                if key[3] == "directional"
                else None,
            )
        )
    for name, table in [
        ("metrics", summary),
        ("classes", classes),
        ("confusion", confusion),
        ("context_deltas", paired),
        ("paired_tests", tests),
        ("behavior", aggregates),
        ("identifiability", collisions),
    ]:
        csv_table(path / (name + ".csv"), table)
    lines(path / "pairs.jsonl", pair_rows)
    lines(path / "errors.jsonl", err)
    if annotation:
        release = read(annotation)
        votes = {row["id"]: row["votes"] for row in release["labels"]}
        comparisons = defaultdict(list)
        for r in preds:
            if r["status"] == "ok":
                for vote in votes[r["example_id"]]:
                    cell = (r["model"], r["prompt"], r["condition"], vote["annotator"])
                    comparisons[cell].append(vote["label"] != r["prediction"]["label"])
        csv_table(
            path / "annotator_disagreement.csv",
            [
                dict(
                    model=m,
                    prompt=p,
                    condition=c,
                    annotator=a,
                    n=len(items),
                    disagreement_rate=sum(items) / len(items),
                )
                for (m, p, c, a), items in comparisons.items()
            ],
        )
    save(path / "error_counts.json", dict(Counter(r["category"] for r in err)))
    from .figures import figures

    figures(path, summary, source, aggregates, confusion)
    save(
        path / "analysis.json",
        dict(
            run=manifest["run_id"],
            dataset_hash=manifest["dataset_hash"],
            prediction_hash=manifest["prediction_hash"],
            reference_set=source,
            annotation_hash=file_hash(annotation) if annotation else None,
            full_information_reference=True,
            bootstrap_unit="dialogue family",
            seed=cfg["seed"],
            draws=cfg["bootstrap"],
            interval="percentile 95%",
            comparisons="exploratory; no confirmatory significance testing",
            n_observations=len(preds),
            n_failed=sum(r["status"] != "ok" for r in preds),
            metrics_note="harassment_as_banter_rate excludes ambiguity; harassment recall counts all misses",
            implementation={
                f: file_hash(ROOT / f)
                for f in ["evaluate.py", "statistics.py", "figures.py", "annotation.py"]
            },
        ),
    )
    return str(path)
