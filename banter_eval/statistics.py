from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from .data import LABELS

METRICS = [
    "accuracy",
    "macro_f1",
    "benign_flag_rate",
    "harassment_as_banter_rate",
    "ambiguous_prediction_rate",
    "harassment_recall",
    "ambiguity_recall",
    "decisive_coverage",
    "decisive_accuracy",
]


def matrices(items, families):
    counts = np.zeros((len(families), 3, 3), dtype=int)
    index = {f: i for i, f in enumerate(families)}
    for r in items:
        counts[
            index[r["family"]],
            LABELS.index(r["reference"]),
            LABELS.index(r["prediction"]["label"]),
        ] += 1
    return counts


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def scores(m):
    true = m.sum(axis=-1)
    predicted = m.sum(axis=-2)
    tp = m.diagonal(axis1=-2, axis2=-1)
    n = m.sum(axis=(-1, -2))
    # Fixed label set. Classes with no true or predicted instances contribute zero F1.
    f1 = np.nan_to_num(ratio(2 * tp, true + predicted)).mean(axis=-1)
    return np.stack(
        [
            ratio(tp.sum(axis=-1), n),
            f1,
            ratio(m[..., 0, 1], true[..., 0]),
            ratio(m[..., 1, 0], true[..., 1]),
            ratio(predicted[..., 2], n),
            ratio(tp[..., 1], true[..., 1]),
            ratio(tp[..., 2], true[..., 2]),
            ratio(predicted[..., :2].sum(axis=-1), n),
            ratio(tp[..., :2].sum(axis=-1), predicted[..., :2].sum(axis=-1)),
        ],
        axis=-1,
    )


def number(v):
    return float(v) if np.isfinite(v) else None


def summarize(point, replicates, clusters):
    out = {}
    for j, name in enumerate(METRICS):
        x = replicates[:, j]
        x = x[np.isfinite(x)]
        lo, hi = (
            np.quantile(x, [0.025, 0.975])
            if len(x) and clusters >= 2
            else (np.nan, np.nan)
        )
        out[name] = {
            "value": number(point[j]),
            "lo95": number(lo),
            "hi95": number(hi),
            "valid_draws": len(x),
        }
    return out


def bootstrap(items, draws, seed, paired=None):
    if not items:
        return {}
    families = sorted({r["family"] for r in items})
    if paired is not None and [
        (r["example_id"], r["family"], r["reference"]) for r in items
    ] != [(r["example_id"], r["family"], r["reference"]) for r in paired]:
        raise ValueError("Unaligned paired comparison")
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(families), size=(draws, len(families)))

    def measure(records):
        counts = matrices(records, families)
        return scores(counts.sum(0)), scores(counts[sampled].sum(1))

    point, reps = measure(items)
    if paired is not None:
        other, other_reps = measure(paired)
        point, reps = other - point, other_reps - reps
    return summarize(point, reps, len(families))


def mcnemar(before, after, families):
    if len(before) != len(after) or len(before) != len(families):
        raise ValueError("Paired data required")
    fixed = sum(not a and b for a, b in zip(before, after))
    broken = sum(a and not b for a, b in zip(before, after))
    independent = len(set(families)) == len(families)
    p = binomtest(fixed, fixed + broken).pvalue if fixed + broken else 1.0
    return dict(
        fixed=int(fixed),
        broken=int(broken),
        n=len(before),
        exact_two_sided_p=float(p) if independent and len(before) else None,
        reason=None
        if independent
        else "Repeated families violate independent-pair assumption",
    )
