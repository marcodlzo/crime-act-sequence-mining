"""Score the extraction against the team's hand checks (research question 4).

Run from the project root, after the team fills in the check sheets made by
make_check_sheets.py:
    .venv/Scripts/python src/score_checks.py

Reads labeling/check_acts.csv and labeling/check_verdicts.csv (filled in by
the team) and the keys labeling/check_acts_key.csv and
labeling/check_verdicts_key.csv. Writes results/extraction_accuracy.csv.

Acts: precision is the share of acts the program found that a person agrees
are narrated in the sentence; recall is the share of the acts a person sees
that the program found. Verdicts: the share of decisions where the program's
first final offense matches the offense a person read in the dispositive
portion, and where both agree on whether the accused was acquitted.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELING = ROOT / "labeling"
RESULTS = ROOT / "results"


def parse_labels(cell):
    """A cell such as "stabbing | FLEEING" as a set of labels, uppercase with underscores."""
    if not isinstance(cell, str) or not cell.strip():
        return set()
    return {re.sub(r"\s+", "_", part.strip()).upper() for part in cell.split("|") if part.strip()}


def score_acts(found, true):
    """Micro precision, recall and F1 over all sentences."""
    found_sets = [parse_labels(cell) for cell in found]
    true_sets = [parse_labels(cell) for cell in true]
    hits = sum(len(f & t) for f, t in zip(found_sets, true_sets))
    found_total = sum(len(f) for f in found_sets)
    true_total = sum(len(t) for t in true_sets)
    precision = hits / found_total if found_total else 0.0
    recall = hits / true_total if true_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"sentences": len(found_sets), "precision": precision, "recall": recall, "f1": f1}


def score_verdicts(found, true):
    """Offense accuracy over convictions, and agreement on acquittal over all decisions."""
    yes = true["true_acquitted"].astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1"])
    found_acquitted = found["acquitted"].astype(bool).to_numpy()
    convicted = ~yes.to_numpy()
    found_offense = [sorted(parse_labels(cell.split("|")[0] if isinstance(cell, str) else "")) for cell in found["final_offenses"]]
    true_offense = [sorted(parse_labels(cell)) for cell in true["true_offense"]]
    matches = [f == t for f, t, keep in zip(found_offense, true_offense, convicted) if keep]
    return {
        "decisions": len(true),
        "offense_accuracy": sum(matches) / len(matches) if matches else 0.0,
        "acquittal_accuracy": float((found_acquitted == yes.to_numpy()).mean()),
    }


def main():
    acts = pd.read_csv(LABELING / "check_acts.csv").merge(pd.read_csv(LABELING / "check_acts_key.csv"), on="item_id")
    verdicts = pd.read_csv(LABELING / "check_verdicts.csv").merge(
        pd.read_csv(LABELING / "check_verdicts_key.csv"), on="item_id"
    )
    act_scores = score_acts(acts["found_acts"], acts["true_acts"])
    verdict_scores = score_verdicts(verdicts, verdicts)
    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame([{"check": "acts", **act_scores}, {"check": "verdicts", **verdict_scores}])
    table.to_csv(RESULTS / "extraction_accuracy.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
