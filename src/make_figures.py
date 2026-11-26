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


def draw_act_frequency(frequency, top=20):
    rows = frequency.head(top)[::-1]
    fig, ax = new_axes(6.5, 0.27 * len(rows) + 0.9)
    bars = ax.barh([f"{pretty(label)} ({row.category})" for label, row in rows.iterrows()], rows["percent"],
                   height=0.6, color=BLUE)
    ax.bar_label(bars, labels=[f"{p:.0f}%" for p in rows["percent"]], padding=3, fontsize=7.5, color=INK)
    ax.set_xlabel("Share of decisions that narrate the act (%)", color=INK, fontsize=9)
    ax.xaxis.grid(color=GRID, linewidth=0.8)
    save(fig, "fig2_act_frequency.png")


def draw_model_scores(scores):
    cv = scores[(scores["acts"] == "all acts") & scores["split"].str.contains("cross-validation")]
    fig, axes = new_axes(6.5, 3.0, ncols=2)
    levels = [("group", "Kind of crime"), ("offense", "Exact offense")]
    width = 0.26
    for ax, metric, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro-F1"]):
        for i, model in enumerate(MODEL_COLORS):
            rows = cv[cv["model"] == model].set_index("level").loc[[level for level, _ in levels]]
            positions = [x + (i - 1) * width for x in range(len(levels))]
            bars = ax.bar(positions, rows[metric], width=width * 0.92, color=MODEL_COLORS[model],
                          label=MODEL_NAMES[model], yerr=rows[f"{metric}_std"], ecolor=INK,
                          error_kw={"elinewidth": 0.7, "capsize": 2})
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in rows[metric]], padding=2, fontsize=7, color=INK)
        ax.set_xticks(range(len(levels)), [name for _, name in levels])
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.yaxis.grid(color=GRID, linewidth=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig3_model_scores.png")


def draw_confusion(predictions):
    chosen = predictions[(predictions["acts"] == "all acts") & (predictions["level"] == "group")
                         & (predictions["model"] == "logistic")]
    table = confusion_share(chosen)
    fig, ax = new_axes(6.2, 5.2)
    image = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    names = [pretty(c) for c in table.columns]
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            value = table.iat[i, j]
            if value >= 1:
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if value > 55 else INK)
    ax.set_xlabel("Predicted kind of crime", color=INK, fontsize=9)
    ax.set_ylabel("Kind of crime in the verdict", color=INK, fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="% of the row")
    save(fig, "fig4_confusion_group.png")


def main():
    summary = pd.read_csv(RESULTS / "dataset_summary.csv", index_col="year")
    acts = pd.read_csv(PROCESSED / "acts.csv", dtype={"doc_id": str})
    cases = pd.read_csv(PROCESSED / "cases.csv", dtype={"doc_id": str})
    scores = pd.read_csv(RESULTS / "offense_prediction.csv")
    predictions = pd.read_csv(RESULTS / "offense_holdout_predictions.csv")

    print("Figures:")
    draw_decisions_by_year(summary)
    crime_acts = acts[~acts["category"].isin(EXCLUDED_CATEGORIES)]
    frequency = act_frequency(crime_acts, decisions=len(cases))
    frequency.to_csv(RESULTS / "act_frequency.csv")
    draw_act_frequency(frequency)
    draw_model_scores(scores)
    draw_confusion(predictions)


if __name__ == "__main__":
    main()
