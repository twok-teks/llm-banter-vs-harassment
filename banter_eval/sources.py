from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .data import ROOT
from .io import digest, file_hash, lines, read, save

SOURCES = read(ROOT / "sources.json")
RAW = Path("data/raw")
NATIVE = Path("data/native")


def fetch(name):
    return fetch_release(SOURCES[name])


def fetch_release(src):
    path = RAW / src["file"]
    if path.exists():
        if file_hash(path) != src["sha256"]:
            raise ValueError("Existing file has unexpected content")
        return path
    RAW.mkdir(parents=True, exist_ok=True)
    with (
        urlopen(src["url"], timeout=60) as stream,
        NamedTemporaryFile(dir=RAW, delete=False) as tmp,
    ):
        while block := stream.read(1024 * 1024):
            tmp.write(block)
    temp = Path(tmp.name)
    if file_hash(temp) != src["sha256"]:
        raise ValueError("Release checksum mismatch")
    temp.replace(path)
    return path


def missing(s):
    return s is None or s.strip().lower() in {"", "na", "n/a", "[deleted]", "[removed]"}


def audit():
    report = {}
    for name, src in SOURCES.items():
        info = dict(
            src,
            usable_native_records=None,
            usable_primary_labels=0,
            missing=None,
            corrupt=None,
        )
        report[name] = info
        if "file" not in src or not (RAW / src["file"]).exists():
            info["status"] = "not_ingested"
            continue
        path = RAW / src["file"]
        if file_hash(path) != src["sha256"]:
            raise ValueError(f"Unexpected {name} release")
        if name == "cad":
            with zipfile.ZipFile(path) as z, z.open("data/cad_v1_1.tsv") as f:
                raw = list(
                    csv.DictReader(
                        io.TextIOWrapper(f, encoding="utf-8-sig"), delimiter="\t"
                    )
                )
        else:
            with path.open(encoding="utf-8-sig", newline="") as file:
                raw = list(csv.DictReader(file))
        absent = Counter(k for row in raw for k, v in row.items() if missing(v))
        clean, bad, excluded = [], 0, 0
        for r in raw:
            if name == "cad":
                if r["split"] not in {"train", "dev", "test"} or missing(
                    r["meta_text"]
                ):
                    excluded += 1
                    continue
                item = dict(
                    id=r["id"],
                    utterance=digest(r["info_id"]),
                    group=digest(r["info_thread.id"]),
                    parent=digest(r["info_id.parent"])
                    if not missing(r["info_id.parent"])
                    else None,
                    speaker=None
                    if missing(r["meta_author"])
                    else digest(r["meta_author"]),
                    split=r["split"],
                    text=r["meta_text"],
                    label=r["annotation_Primary"],
                )
            elif name == "convabuse":
                labels = [
                    k[9:]
                    for k, v in r.items()
                    if k.startswith("is_abuse.") and v == "1"
                ]
                if len(labels) != 1 or not r["annotator_id"].strip():
                    bad += 1
                    continue
                item = dict(
                    id=r["example_no"],
                    group=digest([r["bot"], r["conv_id"]]),
                    utterance=digest(
                        [
                            r[k]
                            for k in (
                                "bot",
                                "conv_id",
                                "prev_agent",
                                "prev_user",
                                "agent",
                                "user",
                            )
                        ]
                    ),
                    history=[r.get(k) for k in ("prev_agent", "prev_user", "agent")],
                    text=r["user"],
                    label=labels[0],
                    annotator=r["annotator_id"],
                )
            else:
                item = dict(
                    id=r["case_id"],
                    group=digest(r["templ_id"]),
                    text=r["test_case"],
                    label=r["label_gold"],
                )
            if missing(item["text"]) or missing(item["label"]):
                excluded += 1
                continue
            clean.append(
                dict(**item, source="original_public_annotation", dataset=name)
            )
        lines(NATIVE / (name + ".jsonl"), clean)
        unique = {r.get("utterance", r["id"]) for r in clean}
        info.update(
            status="audited",
            raw_rows=len(raw),
            usable_native_records=len(clean),
            unique_utterances=len(unique),
            excluded=excluded,
            missing=dict(absent),
            corrupt=bad,
            label_counts=dict(Counter(r["label"] for r in clean)),
            groups=len({r["group"] for r in clean}),
            duplicate_record_ids=len(clean) - len({r["id"] for r in clean}),
        )
        if name == "cad":
            breaches = {}
            for field in ("group", "speaker", "text"):
                per = defaultdict(set)
                for r in clean:
                    if r[field]:
                        per[r[field]].add(r["split"])
                breaches[field] = sum(len(s) > 1 for s in per.values())
            info["values_in_multiple_official_splits"] = breaches
            info["unavailable_parent_rows"] = sum(
                r["parent"] is not None and r["parent"] not in unique for r in clean
            )
        if name == "convabuse":
            opinions = defaultdict(set)
            for r in clean:
                opinions[r["utterance"]].add(r["label"])
            info["utterances_with_disagreement"] = sum(
                len(o) > 1 for o in opinions.values()
            )
    save(Path("results/source_audit.json"), report)
    return {k: (v["status"], v["usable_native_records"]) for k, v in report.items()}
