"""Run the analysis for research questions 1 to 3 and write the result tables.

Run from the project root, after build_dataset.py:
    .venv/Scripts/python src/analyze.py

Reads data/processed/acts.csv and cases.csv. Writes to results/:
  dataset_summary.csv           decisions per year, how many have act sequences, verdicts
  act_patterns.csv              RQ1: frequent act sequences (GSP)
  act_patterns_by_offense.csv   RQ1: frequent act sequences within each offense, with lift
  act_rules.csv                 RQ2: sequential rules between acts
  next_act_evaluation.csv       RQ2: rules predicting the acts narrated last, against
                                always predicting the most common acts
  offense_prediction_folds.csv  RQ3: accuracy and macro-F1 of each model in each fold
  offense_prediction.csv        RQ3: the same, averaged, plus the hold-out test on the
                                latest years, for each act set and target level
  offense_holdout_predictions.csv  RQ3: every hold-out prediction, for confusion tables
  offense_rules_group.csv, offense_rules_offense.csv
                                RQ3: the <acts> => <offense> rules, trained on all decisions
and saves the trained models (all acts, both levels) to models/offense_models.joblib
for the prototype.

Police procedure (buy-bust, arrest, inventory) is left out of the act sequences,
so the patterns describe what the accused and the victim did.
"""
from pathlib import Path

import joblib
import pandas as pd

from build_sequences import build_sequences
from mine_patterns import evaluate, format_pattern, generate_rules, gsp, rules_to_frame
from predict_offense import cross_validate, make_models, prediction_target, score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "models" / "offense_models.joblib"

EXCLUDED_CATEGORIES = {"law enforcement", "not an act"}
# RQ1 and RQ2: a pattern must appear in at least 5% of the decisions that have
# an act sequence; longer patterns than 4 acts are rare and hard to read.
MIN_SUPPORT = 0.05
MAX_LENGTH = 4
MIN_CONFIDENCE = 0.5
# RQ3. A support of 0.5% lets offenses seen in only 1-2% of decisions have
# rules of their own; at 2% the rule model could only predict common offenses.
MIN_CASES_PER_OFFENSE = 15
RULE_SETTINGS = {"min_support": 0.005, "min_confidence": 0.3, "max_length": 3}
# Prediction is tested with two sets of acts: the criminal acts only, and all
# acts including police procedure, which carries most of the story in drug cases.
ACT_SETS = {"criminal acts": EXCLUDED_CATEGORIES, "all acts": {"not an act"}}
PROTOTYPE_ACT_SET = "all acts"
LEVELS = ["group", "offense"]
FOLDS = 5
HOLDOUT_FROM_YEAR = 2024  # decisions from this year on are the "unseen" test set
SEED = 42


def crime_act_matches(acts):
    return acts[~acts["category"].isin(EXCLUDED_CATEGORIES)]


def summarize_dataset(cases, sequences):
    cases = cases.assign(
        has_sequence=cases["doc_id"].isin(sequences.keys()),
        convicted=(~cases["acquitted"].astype(bool)) & (cases["final_offenses"].fillna("") != ""),
    )
    return cases.groupby("year").agg(
        decisions=("doc_id", "size"),
        with_act_sequence=("has_sequence", "sum"),
        convicted=("convicted", "sum"),
        acquitted=("acquitted", "sum"),
    )


def patterns_frame(patterns, number_of_sequences):
    rows = [
        {"pattern": format_pattern(pattern), "acts": sum(len(itemset) for itemset in pattern),
         "support": support, "decisions": round(support * number_of_sequences)}
        for pattern, support in patterns.items()
    ]
    return pd.DataFrame(rows).sort_values(["acts", "support"], ascending=[False, False])


