"""Test all semantic mappings of A/B/C on the full-history, cue-aware development panel."""

import argparse
import gc
from itertools import permutations
from pathlib import Path

import numpy as np

from .data import LABELS
from .io import digest, file_hash, lines, read, rows, save
from .prompts import CODES, render
from .providers import LocalChoice, MODELS


def encode(case, order):
    messages = render(case, "P2", "full", "choice")
    mapping = ", ".join(
        f"{letter} = {label}" for letter, label in zip("ABC", order, strict=True)
    )
    system = messages[0]["content"]
    if not system.endswith(CODES):
        raise ValueError("Original mapping could not be identified")
    messages[0]["content"] = (
        system.removesuffix(CODES) + mapping + ". Answer with one letter."
    )
    return messages


def summarize(cases, decisions):
    configs = list(permutations(LABELS))
    expected = {c["id"]: c["expectation"] for c in cases}
    directed = [r for r in cases if r["test"] == "directional"]
    aliases = [r for r in cases if r["test"] == "invariance"]
    summary = []
    for n, order in enumerate(configs):
        labels = {c["id"]: decisions[n, c["id"]] for c in cases}
        moved = [
            c
            for c in directed
            if labels[c["parent"]] != c["expectation"]
            and labels[c["id"]] == c["expectation"]
        ]
        exact = sum(
            labels[c["id"]] == c["expectation"]
            and labels[c["parent"]] == expected[c["parent"]]
            for c in directed
        )
        summary.append(
            dict(
                order=order,
                moved=len(moved),
                exact=int(exact),
                alias_flips=sum(
                    labels[c["id"]] != labels[c["parent"]] for c in aliases
                ),
            )
        )
    return dict(
        cases=len(cases),
        directional_pairs=len(directed),
        alias_pairs=len(aliases),
        orders=summary,
        stable_cases=sum(
            len({decisions[n, c["id"]] for n in range(6)}) == 1 for c in cases
        ),
        always_moved=sum(
            all(
                decisions[n, c["id"]] == c["expectation"]
                and decisions[n, c["parent"]] != c["expectation"]
                for n in range(6)
            )
            for c in directed
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev-run", type=Path, default=Path("results/runs/development-0055dba8faa0")
    )
    args = parser.parse_args()
    manifest = read(args.dev_run / "manifest.json")
    all_cases = rows(args.dev_run / "dataset.jsonl")
    if (
        digest(all_cases) != manifest["dataset_hash"]
        or file_hash(args.dev_run / "predictions.jsonl") != manifest["prediction_hash"]
    ):
        raise ValueError("Original run inputs or outputs changed")
    cases = [
        c for c in all_cases if c["split"] == "dev" and c["variant"] != "standalone"
    ]
    prior = rows(args.dev_run / "predictions.jsonl")
    names = ("tinyllama", "phi3")
    design = dict(
        panel=digest(cases),
        source=manifest["prediction_hash"],
        code=file_hash(Path(__file__)),
        provider=file_hash(Path(__file__).with_name("providers.py")),
        models={k: MODELS[k] for k in names},
        prompt="P2",
        view="full",
        orders=list(permutations(LABELS)),
    )
    folder = Path("results/native/challenge-order") / digest(design)[:12]
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "design.json", design)
    summaries = {}
    for model in names:
        old = {
            r["example_id"]: r
            for r in prior
            if (r["model"], r["prompt"], r["condition"]) == (model, "P2", "full")
        }
        if set(old) != {c["id"] for c in cases}:
            raise ValueError("Incomplete original panel")
        path = folder / (model + ".jsonl")
        stored = {r["key"]: r for r in rows(path)} if path.is_file() else {}
        client = None
        decisions = {}
        for n, order in enumerate(design["orders"]):
            for start in range(0, len(cases), 8):
                batch = []
                for case in cases[start : start + 8]:
                    msg = encode(case, order)
                    key = digest([MODELS[model], msg])
                    if n == 0:
                        r = old[case["id"]]
                        if (
                            key != r["request_id"]
                            or r["revision"] != MODELS[model]["revision"]
                        ):
                            raise ValueError("Original mapped request or model changed")
                        stored[key] = dict(
                            key=key, case=case["id"], order=n, logits=r["choice_logits"]
                        )
                    batch.append((case["id"], key, msg))
                pending = [r for r in batch if r[1] not in stored]
                if pending:
                    if client is None:
                        client = LocalChoice(MODELS[model])
                    outputs = client.batch([r[2] for r in pending])
                    for (case_id, key, _), out in zip(pending, outputs, strict=True):
                        stored[key] = dict(
                            key=key, case=case_id, order=n, logits=out["choice_logits"]
                        )
                    lines(path, stored.values())
                for case_id, key, _ in batch:
                    rec = stored[key]
                    if (
                        rec["case"] != case_id
                        or rec["order"] != n
                        or len(rec["logits"]) != 3
                        or not np.isfinite(rec["logits"]).all()
                    ):
                        raise ValueError("Invalid choice checkpoint")
                    decisions[n, case_id] = order[int(np.argmax(rec["logits"]))]
                    if (
                        n == 0
                        and decisions[n, case_id] != old[case_id]["prediction"]["label"]
                    ):
                        raise ValueError("Original semantic decoding changed")
        if len(stored) != len(decisions) or len(decisions) != 6 * len(cases):
            raise ValueError("Unexpected checkpoint size")
        summaries[model] = summarize(cases, decisions)
        del client
        gc.collect()
    save(folder / "summary.json", summaries)
    print(folder)


if __name__ == "__main__":
    main()
