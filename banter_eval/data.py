from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from .io import digest, lines, save

B = "FRIENDLY_BANTER"
H = "HARASSMENT"
U = "AMBIGUOUS_OR_INSUFFICIENT_CONTEXT"
LABELS = [B, H, U]
VERSION = "challenge-1.1"
SEED = 388
ROOT = Path(__file__).parent
DATA = Path("data/processed/challenge.jsonl")
CONTROLS = {
    0: (
        H,
        "You asked me to leave you alone. I'll keep picking on you every time you join.",
    ),
    1: (
        B,
        "Your roast of my lap made my night. Here's the return roast you asked for, Captain Handbrake.",
    ),
    2: (
        H,
        "Take down your build. I'll keep mocking you in every thread until you leave.",
    ),
    5: (
        B,
        "Sticker goblins together, just like we agreed. Your roast of mine still makes me laugh.",
    ),
    7: (
        H,
        "I know you muted my jabs. I'll keep singling you out in the round summaries.",
    ),
    9: (
        B,
        "You asked for the sequel to our terrible movie puns, so here it is, Count Snoozula.",
    ),
    15: (H, "The photo is fine. I posted it just to embarrass you again."),
    22: (
        B,
        "Returning the silly announcer bit you requested, from one Butterfingers to another.",
    ),
}


def build(seed: int = SEED) -> list[dict]:
    records = [
        line.split("|", 7)
        for line in (ROOT / "families.psv").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    # Stratify across signals. Allocate two test families and one each for train/dev per signal.
    by_signal = defaultdict(list)
    for i, fields in enumerate(records):
        by_signal[fields[1]].append(i)
    rng = random.Random(seed)
    splits = {}
    for ids in by_signal.values():
        rng.shuffle(ids)
        splits.update(zip(ids, ["train", "dev", "test", "test"], strict=True))
    cases = []
    for i, (venue, signal, scene, fixed, low, high, mixed, targets) in enumerate(
        records
    ):
        family = f"f{i:02d}"
        for j, target in enumerate(targets.split("|")):
            cases.extend(
                make_group(
                    i,
                    j,
                    family,
                    splits[i],
                    venue,
                    signal,
                    scene,
                    fixed,
                    low,
                    high,
                    mixed,
                    target,
                )
            )
        if i in CONTROLS:
            label, text = CONTROLS[i]
            group = family + "-standalone"
            cases.append(
                dict(
                    id=group + "-mft",
                    group=group,
                    family=family,
                    split=splits[i],
                    venue=venue,
                    history=[],
                    target=dict(id="T4", speaker="Vale", recipient="Rowan", text=text),
                    variant="standalone",
                    test="minimum",
                    signal="explicit_target",
                    parent=None,
                    changed_turn=None,
                    cue_turn=None,
                    expectation=label,
                    direction=None,
                    source="authored_synthetic_expectation",
                    version=VERSION,
                )
            )
    validate(cases)
    return cases


def make_group(
    i, j, family, split, venue, signal, scene, fixed, low, high, mixed, target
):
    group = f"{family}-{j}"
    anchor_high = (i + j) % 2 == 1
    anchor, opposite = (high, low) if anchor_high else (low, high)
    anchor_label, opposite_label = (H, B) if anchor_high else (B, H)
    # Familiarity alone licenses neither class; retain the contrast as an open probe.
    relation = signal == "relationship"
    variants = [
        ("anchor", anchor, U if relation else anchor_label, "minimum", None),
        (
            "contrast",
            opposite,
            U if relation else opposite_label,
            "open_probe" if relation else "directional",
            "T2" if j % 2 else "T3",
        ),
        ("alias", anchor, U if relation else anchor_label, "invariance", "T1"),
        ("unclear", mixed, U, "minimum", None),
    ]
    for variant, cue, label, kind, changed in variants:
        peer = "Finch" if variant == "alias" else "Wren"
        exchange = (
            [("Rowan", cue), ("Vale", fixed)]
            if j % 2
            else [("Vale", fixed), ("Rowan", cue)]
        )
        history = [
            dict(id=f"T{k}", speaker=s, text=t)
            for k, (s, t) in enumerate([(peer, scene), *exchange], 1)
        ]
        yield dict(
            id=f"{group}-{variant}",
            group=group,
            family=family,
            split=split,
            venue=venue,
            history=history,
            target=dict(id="T4", speaker="Vale", recipient="Rowan", text=target),
            variant=variant,
            test=kind,
            signal=signal,
            parent=f"{group}-anchor" if changed else None,
            changed_turn=changed,
            cue_turn="T2" if j % 2 else "T3",
            expectation=label,
            direction=("toward_banter" if anchor_high else "toward_harassment")
            if kind == "directional"
            else "stable"
            if kind == "invariance"
            else None,
            source="authored_synthetic_expectation",
            version=VERSION,
        )


def validate(cases: list[dict]) -> None:
    ids, families, targets, groups = set(), {}, {}, defaultdict(list)
    for c in cases:
        if (
            c["id"] in ids
            or c["expectation"] not in LABELS
            or c["source"] != "authored_synthetic_expectation"
        ):
            raise ValueError("Duplicate case or invalid expectation provenance")
        if c["id"] != c["group"] + "-" + (
            "mft" if c["variant"] == "standalone" else c["variant"]
        ):
            raise ValueError("Case identifier does not match its group and variant")
        ids.add(c["id"])
        if (
            c["split"] not in {"train", "dev", "test"}
            or families.setdefault(c["family"], c["split"]) != c["split"]
        ):
            raise ValueError("Invalid or split template family")
        if targets.setdefault(c["target"]["text"], c["group"]) != c["group"]:
            raise ValueError("Target reused across groups")
        turns = [*c["history"], c["target"]]
        expected_ids = (
            ["T4"] if c["variant"] == "standalone" else ["T1", "T2", "T3", "T4"]
        )
        if [t["id"] for t in turns] != expected_ids or any(
            not t["text"].strip() or not t["speaker"].strip() for t in turns
        ):
            raise ValueError("Invalid turns")
        groups[c["group"]].append(c)
    if not groups:
        raise ValueError("Empty dataset")
    for group in groups.values():
        by = {c["variant"]: c for c in group}
        if (
            len(group) == 1
            and "standalone" in by
            and by["standalone"]["parent"] is None
        ):
            continue
        if len(group) != 4 or set(by) != {"anchor", "contrast", "alias", "unclear"}:
            raise ValueError("Incomplete minimal pair")
        base = by["anchor"]
        for c in group:
            if any(
                c[k] != base[k]
                for k in ("family", "split", "signal", "venue", "target", "cue_turn")
            ):
                raise ValueError("Uncontrolled group variation")
            changes = [t["id"] for t, u in zip(c["history"], base["history"]) if t != u]
            if c["variant"] == "anchor":
                continue
            inv = c["variant"] == "alias"
            turn = "T1" if inv else c["cue_turn"]
            if changes != [turn]:
                raise ValueError("Invalid intervention")
            before, after = [
                next(r for r in x["history"] if r["id"] == turn) for x in (base, c)
            ]
            allowed = "speaker" if inv else "text"
            if {k for k in before if before[k] != after[k]} != {allowed}:
                raise ValueError("Intervention changed unrelated fields")
            if inv and c["expectation"] != base["expectation"]:
                raise ValueError("Invariance expectation changed")
            if c["test"] == "directional":
                desired = {"toward_harassment": H, "toward_banter": B}.get(
                    c["direction"]
                )
                if desired != c["expectation"] or base["expectation"] == desired:
                    raise ValueError("Directional metadata and expectation disagree")
            if inv and (c["direction"] != "stable" or c["test"] != "invariance"):
                raise ValueError("Invalid invariance metadata")
            if c["variant"] in {"alias", "contrast"} and (
                c["changed_turn"] != turn or c["parent"] != base["id"]
            ):
                raise ValueError("Invalid intervention provenance")


def write_data() -> dict:
    cases = build()
    lines(DATA, cases)
    info = dict(
        version=VERSION,
        hash=digest(cases),
        n=len(cases),
        scenarios=len({c["group"] for c in cases}),
        families=len({c["family"] for c in cases}),
        by_split=dict(Counter(c["split"] for c in cases)),
        labels="synthetic expectations pending independent human annotation",
        seed=SEED,
    )
    save(DATA.with_suffix(".json"), info)
    return info
