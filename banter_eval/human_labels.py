"""Export published human labels and summarize agreement without inventing judgments."""

import csv
import io
import math
import shutil
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from . import friendly_intent as csc
from . import public_context as cad
from .evaluate import csv_table
from .io import atomic, digest, file_hash, save
from .public_ratings import checked_source

OUT = Path("data/processed/published-human-labels")
SUMMARY = Path("results/public-evidence/human-labels.json")


def observer_summary(cases):
    yes_yes = no_no = disagreements = 0
    repeated = defaultdict(list)
    split_votes = Counter()
    for case in cases:
        n, yes = case["observers"], case["observer_positive"]
        if n != 6 or not 0 <= yes <= n:
            raise ValueError(
                "Expected six distinct published observer ratings per response"
            )
        yes_yes += math.comb(yes, 2)
        no_no += math.comb(n - yes, 2)
        disagreements += yes * (n - yes)
        split_votes[yes] += 1
        repeated[case["text"]].append(case)
    comparisons = yes_yes + no_no + disagreements
    agreement = (yes_yes + no_no) / comparisons
    positive_fraction = sum(k * v for k, v in split_votes.items()) / (6 * len(cases))
    expected = positive_fraction**2 + (1 - positive_fraction) ** 2
    matched = [
        (a, b)
        for group in repeated.values()
        for a, b in combinations(group, 2)
        if a["scenario"] != b["scenario"]
    ]
    return dict(
        responses=len(cases),
        observer_votes=6 * len(cases),
        votes_by_number_endorsing=dict(sorted(split_votes.items())),
        reader_pair_comparisons=comparisons,
        both_selected=yes_yes,
        both_omitted=no_no,
        disagree=disagreements,
        raw_agreement=agreement,
        fleiss_kappa=(agreement - expected) / (1 - expected) if expected < 1 else None,
        exact_text_cross_situation_pairs=len(matched),
        exact_text_cross_situation_distinct_wordings=len(
            {a["text"] for a, b in matched}
        ),
        exact_text_cross_situation_different_speaker_intent=sum(
            a["reference"] != b["reference"] for a, b in matched
        ),
    )


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    for src in (csc.SOURCE, csc.LICENSE):
        if file_hash(csc.RAW / src["file"]) != src["sha256"]:
            raise ValueError("CSC source checksum mismatch")
    with (csc.RAW / csc.SOURCE["file"]).open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        records = list(csv.DictReader(stream))
    cases = csc.collapse(records)
    with (
        zipfile.ZipFile(checked_source("cad")) as archive,
        archive.open("data/cad_v1_1.tsv") as stream,
    ):
        panel, _ = cad.panel(
            csv.DictReader(
                io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t"
            )
        )
    # Preserve the official categories alongside the derived binary evaluation label.
    csv_table(
        OUT / "cad-replies.csv",
        [
            dict(
                item=r["item"],
                thread=r["thread"],
                parent=r["parent"],
                reply=r["target"],
                original_categories="|".join(r["original_labels"]),
                person_directed=bool(r["reference"]),
            )
            for r in panel
        ],
    )
    csv_table(
        OUT / "csc-responses.csv",
        [
            dict(
                item=r["item"],
                situation=r["situation"],
                response=r["text"],
                speaker_selected_friendly_mockery=r["reference"],
                observers_selecting=r["observer_positive"],
                observers_total=r["observers"],
                observer_majority=(
                    "selected"
                    if 2 * r["observer_positive"] > r["observers"]
                    else "omitted"
                    if 2 * r["observer_positive"] < r["observers"]
                    else "tie"
                ),
            )
            for r in cases
        ],
    )
    csv_table(
        OUT / "csc-observer-votes.csv",
        [
            dict(
                item=digest([r["global_speaker"], r["global_context_name"]]),
                observer=digest(r["global_evaluator"]),
                selected_friendly_mockery=csc.selected(r["intentions_by_evaluator"]),
            )
            for r in records
        ],
    )
    shutil.copyfile(csc.RAW / csc.LICENSE["file"], OUT / "CSC-LICENSE.txt")
    atomic(
        OUT / "SOURCES.txt",
        "CAD v1.1, Vidgen et al. (2021), CC BY 4.0. https://doi.org/10.5281/zenodo.4881008\n"
        "License: https://creativecommons.org/licenses/by/4.0/\n"
        "Subset of 248 Reddit replies with parents. Repeated annotation rows are merged, "
        "IDs hashed, and person-directed abuse derived from the published categories.\n\n"
        "Conversational Sarcasm Corpus Part 1, Jang, Braun and Frassinelli (2023), "
        "Jang and Frassinelli (2024). https://github.com/CoPsyN/CSC\n"
        "See CSC-LICENSE.txt. Speaker and observer selections indicate whether friendly mockery was "
        "one intended purpose. Exports pseudonymize identifiers and derive vote counts and strict majorities. "
        "A tie is retained. Responses were elicited in written situations. No recipient ratings are present.\n",
    )
    result = observer_summary(cases)
    result.update(cad_replies=len(panel), csc_source_sha256=csc.SOURCE["sha256"])
    save(SUMMARY, result)
    print(SUMMARY, OUT)


if __name__ == "__main__":
    export()
