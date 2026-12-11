"""Analyze original ConvAbuse ratings on the published five-level scale."""

import csv
from collections import defaultdict
from itertools import combinations

from sklearn.metrics import cohen_kappa_score

from .evaluate import csv_table
from .io import digest, file_hash, save
from .sources import RAW, SOURCES


def checked_source(name):
    source = SOURCES[name]
    path = RAW / source["file"]
    if file_hash(path) != source["sha256"]:
        raise ValueError(f"Unexpected {name} source checksum")
    return path


def agreement(records):
    ratings = defaultdict(lambda: defaultdict(set))
    scale = [-3, -2, -1, 0, 1]
    n_rows = 0
    for row in records:
        n_rows += 1
        item = digest(
            [
                row[k]
                for k in ("bot", "conv_id", "prev_agent", "prev_user", "agent", "user")
            ]
        )
        levels = [level for level in scale if row[f"is_abuse.{level}"] == "1"]
        if len(levels) != 1 or not row["annotator_id"].strip():
            raise ValueError("Invalid original rating")
        ratings[item][row["annotator_id"]].add(levels[0])
    pairs = defaultdict(list)
    eligible = disagreements = conflicting = votes = 0
    for opinions in ratings.values():
        conflicting += sum(len(s) > 1 for s in opinions.values())
        unique = sorted((r, next(iter(s))) for r, s in opinions.items() if len(s) == 1)
        votes += len(unique)
        if len(unique) >= 2:
            eligible += 1
            disagreements += len({v for _, v in unique}) > 1
        for (a, x), (b, y) in combinations(unique, 2):
            pairs[a, b].append((x, y))
    results = []
    for (a, b), items in sorted(pairs.items()):
        left, right = zip(*items)
        kappa = (
            cohen_kappa_score(left, right, labels=scale)
            if len(set(left + right)) > 1
            else None
        )
        matches = sum(x == y for x, y in items)
        results.append(
            dict(
                annotator_a=a,
                annotator_b=b,
                shared_items=len(items),
                exact_matches=matches,
                exact_agreement=matches / len(items),
                unweighted_kappa=kappa,
            )
        )
    total = sum(p["shared_items"] for p in results)
    return results, dict(
        original_rows=n_rows,
        unique_transcripts=len(ratings),
        annotators=len({r for opinions in ratings.values() for r in opinions}),
        consistent_distinct_item_rater_votes=votes,
        conflicting_repeat_item_raters_excluded=conflicting,
        items_with_at_least_two_distinct_raters=eligible,
        items_with_any_disagreement=disagreements,
        pair_item_comparisons=total,
        pooled_exact_agreement=sum(p["exact_matches"] for p in results) / total
        if total
        else None,
        scale=scale,
        weighting="one observation per unordered rater pair and shared transcript; correlated comparisons",
        repeat_rule="Collapse identical repetitions; omit an item-rater when repeated severity ratings conflict.",
        provenance=SOURCES["convabuse"],
    )


def write_agreement(folder):
    with checked_source("convabuse").open(encoding="utf-8-sig", newline="") as stream:
        pairs, summary = agreement(csv.DictReader(stream))
    csv_table(folder / "rater_pairs.csv", pairs)
    save(folder / "convabuse_agreement.json", summary)
