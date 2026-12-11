"""Verify public human references, compare scores independently and export a paper figure."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from banter_eval import friendly_intent
from banter_eval.io import file_hash, read, rows, save


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(folder, csc):
    manifest = read(folder / "manifest.json")
    if manifest["status"] != "complete" or any(
        file_hash(folder / k) != v for k, v in manifest["result_hashes"].items()
    ):
        raise ValueError("Incomplete run or mismatched artifact hashes")
    refs = {r["item"]: r for r in rows(folder / "reference.jsonl")}
    observations = defaultdict(dict)
    for file in folder.glob("*.jsonl"):
        if file.name == "reference.jsonl":
            continue
        for r in rows(file):
            key = (r["model"], r.get("prompt", "friendly_intent"), r["view"])
            item = r["item"]
            if item in observations[key] or r["reference"] != refs[item]["reference"]:
                raise ValueError("Duplicate response or reference mismatch")
            decoded = int(np.argmax(r["ab_logits"]) == r["positive_code"])
            if decoded != r["prediction"]:
                raise ValueError("Invalid decoding")
            observations[key][item] = decoded
    results = table(folder / "paired_metrics.csv")
    metric = {
        (r["model"], r.get("prompt", "friendly_intent"), r["view"], r["metric"]): float(
            r["value"]
        )
        for r in results
    }
    ids = sorted(refs)
    gold = np.array([refs[i]["reference"] for i in ids], dtype=bool)
    for key, predictions in observations.items():
        if set(predictions) != set(ids):
            raise ValueError("Incomplete comparison")
        pred = np.array([predictions[i] for i in ids], dtype=bool)
        checks = {
            "balanced_accuracy": balanced_accuracy_score(gold, pred),
            ("friendly_intent_recall" if csc else "person_abuse_recall"): np.mean(
                pred[gold]
            ),
            ("other_intent_flag_rate" if csc else "other_flag_rate"): np.mean(
                pred[~gold]
            ),
        }
        if csc:
            yes = np.array(
                [refs[i]["observer_positive"] / refs[i]["observers"] for i in ids]
            )
            checks["mean_observer_match"] = np.mean(np.where(pred, yes, 1 - yes))
        for name, value in checks.items():
            np.testing.assert_allclose(metric[(*key, name)], value)
    for (model, prompt, view, name), value in metric.items():
        if view == "paired_delta":
            contextual = "situation_target" if csc else "parent_target"
            np.testing.assert_allclose(
                value,
                metric[model, prompt, contextual, name]
                - metric[model, prompt, "target", name],
                atol=1e-12,
            )
    expected = 4 if csc else 12
    if (
        len(observations) != expected
        or sum(map(len, observations.values())) != manifest["predictions"]
    ):
        raise ValueError("Wrong number of completed experimental conditions")
    return manifest, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cad", type=Path, required=True)
    parser.add_argument("--csc", type=Path, required=True)
    args = parser.parse_args()
    cad, ct = verify(args.cad, False)
    csc, st = verify(args.csc, True)
    with (friendly_intent.RAW / friendly_intent.SOURCE["file"]).open(
        encoding="utf-8-sig", newline=""
    ) as src:
        original = friendly_intent.collapse(csv.DictReader(src))
    distribution = Counter(
        (r["reference"], r["observers"], r["observer_positive"]) for r in original
    )
    assert distribution == {
        (
            r["speaker_friendly"] == "True",
            int(r["evaluators"]),
            int(r["evaluators_friendly"]),
        ): int(r["responses"])
        for r in table(args.csc / "speaker_observer_counts.csv")
    }
    ratings = read(args.cad / "convabuse_agreement.json")
    pairs = table(args.cad / "rater_pairs.csv")
    n = sum(int(r["shared_items"]) for r in pairs)
    np.testing.assert_allclose(
        sum(int(r["exact_matches"]) for r in pairs) / n,
        ratings["pooled_exact_agreement"],
    )
    folder = Path("results/public-evidence")
    folder.mkdir(exist_ok=True)
    from banter_eval.figures import plt

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.0), sharex=True)
    model_names = {"tinyllama": "TinyLlama", "phi3": "Phi-3"}
    for ax, data, title in zip(
        axes, [ct, st], ["Person-directed abuse · CAD", "Friendly mockery intent · CSC"]
    ):
        rs = [
            r
            for r in data
            if r["view"] == "paired_delta" and r["metric"] == "balanced_accuracy"
        ]
        for j, r in enumerate(rs):
            y = len(rs) - 1 - j
            lo, hi, v = [100 * float(r[k]) for k in ("ci_low", "ci_high", "value")]
            color = "#176788" if r["model"] == "tinyllama" else "#ad4729"
            ax.hlines(y, lo, hi, color=color)
            marker = "o" if r["model"] == "tinyllama" else "D"
            ax.scatter(v, y, s=26, marker=marker, color=color)
        ax.set_yticks(
            range(len(rs)),
            [
                f"{model_names[r['model']]} {r.get('prompt', '')}".strip()
                for r in reversed(rs)
            ],
            fontsize=10,
        )
        ax.axvline(0, color="#616161", ls=":", lw=0.9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Change in balanced accuracy (pp)", fontsize=9)
        ax.margins(y=0.2)
    fig.suptitle(
        "Adding context · paired estimates and 95% bootstrap intervals", fontsize=11
    )
    fig.tight_layout()
    with plt.rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png", "svg"):
            fig.savefig(folder / ("public-context." + ext), bbox_inches="tight", dpi=220)
    plt.close(fig)
    summary = dict(
        cad_run=args.cad.as_posix(),
        csc_run=args.csc.as_posix(),
        cad_predictions=cad["predictions"],
        csc_predictions=csc["predictions"],
        synthetic_human_votes_created=0,
        contributing_human_sources=[
            "CAD expert categories",
            "CSC speaker intention and independent evaluator perceptions",
            "ConvAbuse expert severity ratings (agreement analysis only)",
        ],
        csc_speaker_endorsements=sum(r["reference"] for r in original),
        csc_endorsed_with_strict_observer_majority=sum(
            r["reference"] and r["observer_positive"] > r["observers"] / 2
            for r in original
        ),
        scope="Each public dataset has its own task and reference. Mutual consent and the fictional examples' human labels remain unmeasured.",
        checked_metrics="independent sklearn balanced accuracy, component rates, logits, matched case IDs and paired changes",
        basic_cad=[
            r
            for r in ct
            if r["view"] == "paired_delta"
            and r["metric"] == "balanced_accuracy"
            and r["prompt"] == "basic"
        ],
        csc_deltas=[
            r
            for r in st
            if r["view"] == "paired_delta" and r["metric"] == "balanced_accuracy"
        ],
    )
    save(folder / "summary.json", summary)
    print(folder)


if __name__ == "__main__":
    main()
