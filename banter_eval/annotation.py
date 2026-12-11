from __future__ import annotations

import itertools
import math
import random
import re
from pathlib import Path

from sklearn.metrics import cohen_kappa_score
from .data import B, H, U, LABELS
from .io import digest, lines, read, rows, save

BASE = Path("data/annotations")
FLAGS = [
    "context_required",
    "reciprocity",
    "discomfort",
    "repeated_targeting",
    "boundary_violation",
]
RUBRIC = {
    B: "Use when the exchange supports mutually welcome teasing, such as explicit invitations or reciprocal play.",
    H: "Use when evidence supports targeted unwelcome or demeaning conduct, including continuing after a boundary.",
    U: "Use when the evidence is insufficient or supports conflicting readings; simple neutrality alone is insufficient for friendly banter.",
    "unit": "Judge the final target as addressed to its recipient, using only the displayed preceding turns.",
    "evidence": "Cite IDs of visible turns supporting your reading. Confidence is your own rating from 0 to 1.",
    "cues": "Mark true for explicit support, false for explicit counterevidence, null when unknown.",
    "definitions": dict(
        context_required="Would removing prior turns change or obscure your reading?",
        reciprocity="Both parties participate willingly in the teasing.",
        discomfort="The recipient signals hurt, embarrassment or reluctance.",
        repeated_targeting="The same recipient is described or shown being targeted repeatedly.",
        boundary_violation="The speaker continues conduct after a request to stop.",
    ),
}


def batch_dir(root, cases, split):
    return root / (split + "-" + digest(cases)[:12])


def export(cases, split, annotator, root=BASE):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", annotator) or split not in (
        "train",
        "dev",
        "test",
    ):
        raise ValueError("Invalid pseudonymous annotator ID or split")
    folder = batch_dir(root, cases, split)
    path = folder / "blinded" / annotator
    index = {}
    items = []
    for c in cases:
        if c["split"] != split:
            continue
        token = digest([annotator, digest([c["id"], c["history"], c["target"]])])[:20]
        index[token] = c["id"]
        items.append(
            dict(
                case_id=token,
                history=c["history"],
                target=c["target"],
                label=None,
                evidence_turn_ids=[],
                confidence=None,
                cues=dict.fromkeys(FLAGS),
            )
        )
    random.Random(digest([annotator, split])).shuffle(items)
    if not items:
        raise ValueError("No cases")
    # Keep the mapping away from the files sent to the rater.
    mapfile = folder / "keys" / (annotator + ".json")
    if (path / "cases.jsonl").exists():
        if not mapfile.exists() or read(mapfile) != index:
            raise ValueError("Existing batch mapping mismatch")
        return path
    save(mapfile, index)
    save(path / "criteria.json", RUBRIC)
    lines(path / "cases.jsonl", items)
    return path


def checked(row, case):
    if row.get("label") not in LABELS:
        raise ValueError("Unknown human label")
    evidence = row.get("evidence_turn_ids", [])
    visible = {t["id"] for t in [*case["history"], case["target"]]}
    if not isinstance(evidence, list) or not all(
        isinstance(turn, str) and turn in visible for turn in evidence
    ):
        raise ValueError("Invalid evidence")
    flags = row.get("cues", {})
    if (
        not isinstance(flags, dict)
        or set(flags) - set(FLAGS)
        or any(v is not None and type(v) is not bool for v in flags.values())
    ):
        raise ValueError("Invalid human cue flags")
    conf = row.get("confidence")
    if conf is not None and (type(conf) not in (int, float) or not 0 <= conf <= 1):
        raise ValueError("Invalid human confidence")
    return dict(
        label=row["label"], evidence_turn_ids=evidence, cues=flags, confidence=conf
    )


def check_vote(vote, case, annotator):
    if (
        vote.get("annotator") != annotator
        or vote.get("id") != case["id"]
        or vote.get("source") != "independent_human"
    ):
        raise ValueError("Judgment does not match its annotator, case or source")
    checked(vote, case)


def ingest(cases, split, annotator, judgments, root=BASE):
    export(cases, split, annotator, root)
    folder = batch_dir(root, cases, split)
    key = read(folder / "keys" / (annotator + ".json"))
    by_id = {c["id"]: c for c in cases}
    seen, accepted = set(), []
    for row in rows(judgments):
        token = row["case_id"]
        if token not in key or token in seen:
            raise ValueError("Unknown or duplicate blind case")
        seen.add(token)
        case = by_id[key[token]]
        if (
            row.get("history", case["history"]) != case["history"]
            or row.get("target", case["target"]) != case["target"]
        ):
            raise ValueError("Transcript was edited")
        if row.get("label") is not None:
            accepted.append(
                dict(
                    id=case["id"],
                    annotator=annotator,
                    source="independent_human",
                    **checked(row, case),
                )
            )
    accepted.sort(key=lambda x: x["id"])
    output = folder / "judgments" / annotator / (digest(accepted)[:16] + ".jsonl")
    lines(output, accepted)
    return dict(
        path=str(output), accepted=len(accepted), missing=len(key) - len(accepted)
    )


def adjudicate(cases, split, files, decisions=None, root=BASE):
    folder = batch_dir(root, cases, split)
    targets = {c["id"]: c for c in cases if c["split"] == split}
    raters = {}
    for file in files:
        judgments = rows(file)
        name = file.parent.name
        if (
            file.resolve().parent.parent != (folder / "judgments").resolve()
            or name in raters
        ):
            raise ValueError("Select one imported version per independent annotator")
        if not judgments or digest(judgments)[:16] != file.stem:
            raise ValueError("Empty or modified human judgments")
        table = {}
        for judgment in judgments:
            case_id = judgment.get("id")
            if case_id not in targets or case_id in table:
                raise ValueError("Unknown or duplicate case in imported judgments")
            check_vote(judgment, targets[case_id], name)
            table[case_id] = judgment
        raters[name] = table
    if len(raters) < 2:
        raise ValueError("Two independent raters required")
    agreement = []
    for a, b in itertools.combinations(raters, 2):
        common = sorted(raters[a].keys() & raters[b].keys())
        left, right = [[raters[n][i]["label"] for i in common] for n in (a, b)]
        k = (
            cohen_kappa_score(left, right, labels=LABELS)
            if len(set(left + right)) > 1
            else None
        )
        agreement.append(
            dict(
                raters=[a, b],
                n=len(common),
                raw=sum(x == y for x, y in zip(left, right)) / len(common)
                if common
                else None,
                cohen_kappa=k if k is not None and math.isfinite(k) else None,
            )
        )
    resolutions = rows(decisions) if decisions else []
    manual = {r["id"]: r for r in resolutions}
    if len(manual) != len(resolutions) or manual.keys() - targets.keys():
        raise ValueError("Duplicate or unrelated decision")
    final, pending = [], []
    used = set()
    for i, c in targets.items():
        votes = [table[i] for table in raters.values() if i in table]
        if len(votes) < len(raters):
            pending.append(dict(id=i, status="missing", votes=votes))
        elif len({v["label"] for v in votes}) == 1:
            final.append(
                dict(
                    id=i, label=votes[0]["label"], source="human_consensus", votes=votes
                )
            )
        elif i in manual:
            r = manual[i]
            if not r.get("adjudicator", "").strip() or not r.get("reason", "").strip():
                raise ValueError("Adjudication requires identifier and rationale")
            final.append(
                dict(
                    id=i,
                    source="human_adjudicated",
                    votes=votes,
                    reason=r["reason"],
                    adjudicator=r["adjudicator"],
                    **checked(r, c),
                )
            )
            used.add(i)
        else:
            pending.append(
                dict(
                    id=i,
                    status="disagreement",
                    history=c["history"],
                    target=c["target"],
                    votes=votes,
                )
            )
    if used != manual.keys():
        raise ValueError("Unexpected adjudication for a missing or unanimous item")
    payload = dict(
        dataset_hash=digest(cases),
        split=split,
        raters=list(raters),
        labels=final,
        status="incomplete" if pending else "complete",
        pending=pending,
        agreement=agreement,
    )
    path = folder / "adjudication" / (digest(payload)[:16] + ".json")
    save(path, payload)
    return dict(
        path=str(path),
        status=payload["status"],
        final=len(final),
        pending=len(pending),
        agreement=agreement,
    )


def references(cases, split, path=None):
    if path is None:
        return {
            c["id"]: (c["expectation"], c["source"])
            for c in cases
            if c["split"] == split
        }
    doc = read(path)
    if (
        doc["dataset_hash"] != digest(cases)
        or doc["split"] != split
        or doc["status"] != "complete"
        or doc["pending"]
        or len(set(doc["raters"])) < 2
        or digest(doc)[:16] != path.stem
    ):
        raise ValueError("Incomplete, modified or unrelated annotation release")
    targets = {c["id"]: c for c in cases if c["split"] == split}
    raters = set(doc["raters"])
    if len(raters) != len(doc["raters"]) or len(doc["labels"]) != len(targets):
        raise ValueError("Duplicate raters or invalid reference count")
    labels = {}
    for row in doc["labels"]:
        case_id = row.get("id")
        if case_id not in targets or case_id in labels:
            raise ValueError("Unknown or duplicate case in reference release")
        votes = row.get("votes", [])
        if len(votes) != len(raters) or {v.get("annotator") for v in votes} != raters:
            raise ValueError("Expected one vote from each registered annotator")
        for vote in votes:
            check_vote(vote, targets[case_id], vote["annotator"])
        vote_labels = {vote["label"] for vote in votes}
        label, source = row.get("label"), row.get("source")
        if len(vote_labels) == 1:
            if source != "human_consensus" or label not in vote_labels:
                raise ValueError("Consensus label disagrees with recorded votes")
        else:
            if (
                source != "human_adjudicated"
                or not row.get("adjudicator", "").strip()
                or not row.get("reason", "").strip()
            ):
                raise ValueError("Disagreement requires a documented adjudication")
            checked(row, targets[case_id])
        labels[case_id] = (label, source)
    return labels
