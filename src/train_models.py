"""Create the offense models the prototype uses, and save them.

Run from the project root, after build_dataset.py:
    .venv/Scripts/python src/train_models.py

analyze.py runs this step too, after it has scored the models (research
question 3). Run this script alone to remake the models without redoing the
whole analysis, for example after the act lexicon changes.

The models are trained on every convicted decision with at least one act,
using all acts (police procedure included, which carries most of the story in
drug cases). For each target level, the kind of crime ("group") and the exact
offense, the three models of predict_offense.py are trained:
  majority          the baseline
  logistic          gives the probability of each offense
  sequential rules  gives the <acts> => <offense> rule behind its prediction

Writes:
  models/offense_models.joblib       the models, the act set, and how they were made
  results/offense_rules_group.csv    the rules of the sequential-rule model, by kind of crime
  results/offense_rules_offense.csv  the same, by exact offense
"""
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from build_sequences import build_sequences
from mine_patterns import rules_to_frame
from predict_offense import make_models, prediction_target

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "models" / "offense_models.joblib"

LEVELS = ["group", "offense"]
# Offenses with fewer convicted decisions than this are grouped as OTHER.
MIN_CASES_PER_OFFENSE = 15
# A support of 0.5% lets offenses seen in only 1-2% of decisions have rules of
# their own; at 2% the rule model could only predict common offenses.
RULE_SETTINGS = {"min_support": 0.005, "min_confidence": 0.3, "max_length": 3}
# The act set the prototype's models are trained on.
PROTOTYPE_ACT_SET = "all acts"
PROTOTYPE_EXCLUDED = {"not an act"}


def training_data(acts, cases, excluded, level, min_cases=MIN_CASES_PER_OFFENSE):
    """The decisions a model learns from, their act sequences, and the offense (or group) of each.

    Acts in the `excluded` categories are dropped first; a decision needs at
    least one remaining act and a conviction.
    """
    sequences = build_sequences(acts[~acts["category"].isin(excluded)], min_distinct=1)
    target = prediction_target(cases, min_cases, docs=sequences.keys(), level=level)
    docs = list(target.index)
    return docs, [sequences[d] for d in docs], list(target)


def train_models(acts, cases, excluded=PROTOTYPE_EXCLUDED, act_set=PROTOTYPE_ACT_SET,
                 min_cases=MIN_CASES_PER_OFFENSE, rule_settings=RULE_SETTINGS):
    """Train every model at every level on all the decisions, and describe how they were made."""
    levels, decisions, classes = {}, {}, {}
    for level in LEVELS:
        docs, sequences, labels = training_data(acts, cases, excluded, level, min_cases)
        if not docs:
            raise ValueError(f"no convicted decision with an act to train the {level} models on")
        levels[level] = {name: make().fit(sequences, labels) for name, make in make_models(rule_settings).items()}
        decisions[level] = len(docs)
        classes[level] = sorted(set(labels))
    years = cases["year"] if "year" in cases else pd.Series(dtype=int)
    return {
        "levels": levels,
        "act_set": act_set,
        "excluded": set(excluded),
        "decisions": decisions,
        "classes": classes,
        "rule_settings": dict(rule_settings),
        "min_cases_per_offense": min_cases,
        "years": [int(years.min()), int(years.max())] if len(years) else None,
        "trained_on": date.today().isoformat(),
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }


def save_models(bundle, model_path=MODEL_PATH, results=RESULTS):
    """Save the models for the prototype and the rules of each sequential-rule model."""
    model_path, results = Path(model_path), Path(results)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    for level, models in bundle["levels"].items():
        rules_to_frame(models["sequential rules"].rules).to_csv(results / f"offense_rules_{level}.csv", index=False)
    joblib.dump(bundle, model_path)


def describe(bundle):
    lines = [f"Models trained on {bundle['act_set']} (decisions from {bundle['years'][0]} to {bundle['years'][1]})"
             if bundle["years"] else f"Models trained on {bundle['act_set']}"]
    for level, models in bundle["levels"].items():
        lines.append(f"  {level}: {bundle['decisions'][level]:,} decisions, {len(bundle['classes'][level])} classes, "
                     f"{len(models['sequential rules'].rules):,} rules")
    return "\n".join(lines)


def main():
    acts = pd.read_csv(PROCESSED / "acts.csv", dtype={"doc_id": str})
    cases = pd.read_csv(PROCESSED / "cases.csv", dtype={"doc_id": str}, keep_default_na=False)
    bundle = train_models(acts, cases)
    save_models(bundle)
    print(describe(bundle))
    print(f"Saved to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
