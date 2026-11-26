"""Make the paper's figures from the results.

Run from the project root, after analyze.py:
    .venv/Scripts/python src/make_figures.py

Writes to results/figures/:
  fig1_decisions_by_year.png   criminal decisions per year: convictions, acquittals, and others
  fig2_act_frequency.png       how many decisions narrate each criminal act
  fig3_model_scores.png        RQ3: accuracy and macro-F1 of the three models (cross-validation)
  fig4_confusion_group.png     RQ3: which kinds of crime the logistic regression confuses
                               (hold-out test on 2024-2025)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only
import matplotlib.pyplot as plt
import pandas as pd

from analyze import EXCLUDED_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

INK, MUTED, GRID = "#1d1b16", "#57534a", "#e1e0d9"
# The first three slots of a palette checked for color-blind separation, plus
# a neutral gray for "other" and the baseline.
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b9b6ab"
MODEL_COLORS = {"majority": GRAY, "sequential rules": ORANGE, "logistic": BLUE}
MODEL_NAMES = {"majority": "Majority (baseline)", "sequential rules": "Sequential rules", "logistic": "Logistic regression"}


def confusion_share(predictions):
    """Percentage of each true class predicted as each class; rows sum to 100."""
    classes = sorted(set(predictions["true"]) | set(predictions["predicted"]))
    table = pd.crosstab(predictions["true"], predictions["predicted"], normalize="index") * 100
    return table.reindex(index=classes, columns=classes, fill_value=0.0)


def act_frequency(acts, decisions):
    """How many decisions narrate each act, and the share of all decisions."""
    per_act = acts.groupby("label").agg(n=("doc_id", "nunique"), category=("category", "first"))
    per_act["percent"] = per_act["n"] / decisions * 100
    return per_act.sort_values("n", ascending=False)


def pretty(label):
    return label.replace("_", " ").lower().capitalize()


def new_axes(width, height, nrows=1, ncols=1):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), dpi=300)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    # bbox_inches="tight" keeps a figure-level legend and long axis labels inside the image.
    fig.savefig(FIGURES / name, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  {FIGURES / name}")


def draw_decisions_by_year(summary):
    other = summary["decisions"] - summary["convicted"] - summary["acquitted"]
    fig, ax = new_axes(6.5, 3.2)
    bottom = pd.Series(0, index=summary.index)
    for values, label, color in [(summary["convicted"], "Conviction", BLUE),
                                 (summary["acquitted"], "Acquittal", ORANGE),
                                 (other, "No conviction found (e.g., petitions)", GRAY)]:
        ax.bar(summary.index, values, bottom=bottom, width=0.7, color=color, label=label, edgecolor="white", linewidth=1)
        bottom = bottom + values
    ax.set_xticks(summary.index, summary.index, rotation=0)
    ax.set_ylabel("Criminal decisions", color=INK, fontsize=9)
    ax.yaxis.grid(color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "fig1_decisions_by_year.png")


