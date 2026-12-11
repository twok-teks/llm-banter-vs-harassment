from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mpl").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .data import LABELS

COLORS = ["#146c94", "#ba4a24", "#497644", "#785790", "#303030"]


def figures(path, summary, source, behavior, confusion):
    figdir = path / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    subtitle = (
        "Reference: authored expectations (provisional)"
        if source == "provisional"
        else "Reference: independent human judgments"
    )
    models = list(dict.fromkeys(r["model"] for r in summary))
    prompts = list(dict.fromkeys(r["prompt"] for r in summary))
    windows = [
        c
        for c in ("none", "short", "full")
        if any(r["condition"] == c for r in summary)
    ]
    indexed = {
        (r["model"], r["prompt"], r["condition"], r["metric"]): r for r in summary
    }
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    def export(fig, name, title):
        fig.suptitle(title + "\n" + subtitle, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        for ext in ("svg", "pdf", "png"):
            fig.savefig(figdir / f"{name}.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(
        1, len(prompts), figsize=(3.0 * len(prompts), 3.5), squeeze=False, sharey=True
    )
    for ax, p in zip(axes[0], prompts):
        for k, m in enumerate(models):
            x = np.arange(len(windows)) + (k - (len(models) - 1) / 2) * 0.065
            records = [indexed.get((m, p, c, "macro_f1"), {}) for c in windows]
            y = [r.get("value") for r in records]
            ax.plot(x, y, "o-", color=COLORS[k % len(COLORS)], label=m, ms=4)
            for pos, r in zip(x, records):
                if r.get("lo95") is not None:
                    ax.vlines(
                        pos, r["lo95"], r["hi95"], color=COLORS[k % len(COLORS)], lw=1
                    )
        ax.set(
            xticks=range(len(windows)),
            xticklabels=windows,
            title=p,
            xlabel="Preceding context",
            ylim=(-0.025, 1.025),
        )
    axes[0, 0].set_ylabel("Macro-F1 against reference")
    axes[0, -1].legend(fontsize=7)
    export(
        fig,
        "context-prompt",
        "Context window and prompt formulation · 95% family bootstrap intervals",
    )
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.1 * len(models), 3.4), squeeze=False, sharey=True
    )
    for ax, m in zip(axes[0], models):
        for j, p in enumerate(prompts):
            x, y = [], []
            for c in windows:
                x.append(indexed.get((m, p, c, "benign_flag_rate"), {}).get("value"))
                y.append(
                    indexed.get((m, p, c, "harassment_as_banter_rate"), {}).get("value")
                )
            ax.plot(x, y, color=COLORS[j % 5], alpha=0.65, label=p)
            for i, (a, b) in enumerate(zip(x, y)):
                ax.plot(
                    a if a is not None else np.nan,
                    b if b is not None else np.nan,
                    marker=["o", "s", "^"][i],
                    color=COLORS[j % 5],
                    ms=5,
                )
        ax.set(
            xlim=(-0.04, 1.04),
            ylim=(-0.04, 1.04),
            xlabel="Banter flagged as harassment",
            title=m,
        )
    axes[0, 0].set_ylabel("Harassment called banter")
    axes[0, -1].legend(fontsize=7)
    export(
        fig,
        "tradeoff",
        "Moderation tradeoff · "
        + ", ".join(
            f"{s} {w}" for s, w in zip(["circle", "square", "triangle"], windows)
        ),
    )
    # The prompt/window facets above cover all cells. Show confusion for the predeclared first prompt at full window.
    cond = "full" if "full" in windows else windows[-1]
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.2 * len(models), 3.1), squeeze=False
    )
    for m, ax in zip(models, axes[0]):
        cm = np.zeros((3, 3), int)
        for r in confusion:
            if (r["model"], r["prompt"], r["condition"]) == (m, prompts[0], cond):
                cm[LABELS.index(r["reference"]), LABELS.index(r["prediction"])] = r["n"]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        for (i, j), n in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n > cm.max() * 0.55 else "black",
            )
        ax.set(
            xticks=range(3),
            yticks=range(3),
            xticklabels=["Banter", "Harass.", "Ambig."],
            yticklabels=["Banter", "Harass.", "Ambig."],
            title=m,
            xlabel="Prediction",
        )
    axes[0, 0].set_ylabel("Reference")
    export(fig, "confusion", f"Confusion counts · {prompts[0]} · {cond} context")
    subset = [
        r
        for r in behavior
        if r["condition"] == "full"
        and r["prompt"] == prompts[0]
        and r["test"] == "directional"
    ]
    if subset:
        signals = sorted({r["signal"] for r in subset})
        fig, ax = plt.subplots(figsize=(7, 3.7))
        for i, m in enumerate(models):
            found = {
                r["signal"]: r["exact_pair_rate"] for r in subset if r["model"] == m
            }
            x = np.arange(len(signals)) + (i - (len(models) - 1) / 2) * 0.16
            ax.scatter(
                x, [found.get(s, np.nan) for s in signals], label=m, color=COLORS[i % 5]
            )
        ax.set(
            xticks=range(len(signals)),
            xticklabels=signals,
            ylim=(-0.04, 1.04),
            ylabel="Both labels match reference",
        )
        ax.tick_params(axis="x", rotation=15)
        ax.legend(fontsize=7)
        export(fig, "interventions", f"Directional pairs · {prompts[0]} · full context")
