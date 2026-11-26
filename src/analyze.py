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


def patterns_by_offense(sequences, target, min_decisions, min_support, max_length):
    """Frequent act patterns within each offense, and how much more common they are there.

    `lift` is the pattern's support among decisions of that offense divided
    by its support among all other convicted decisions (a small constant
    keeps it finite when a pattern never appears elsewhere). High lift marks
    a pattern typical of that offense rather than of crime narratives in general.
    """
    from mine_patterns import support as pattern_support

    rows = []
    convicted = [doc for doc in target.index if doc in sequences]
    for offense, docs in target[target.index.isin(convicted)].groupby(target).groups.items():
        if offense == "OTHER" or len(docs) < min_decisions:
            continue
        inside = [sequences[d] for d in docs]
        outside = [sequences[d] for d in convicted if target[d] != offense]
        for pattern, support in gsp(inside, min_support, max_length).items():
            elsewhere = pattern_support(pattern, outside) if outside else 0.0
            rows.append({"offense": offense, "decisions": len(docs), "pattern": format_pattern(pattern),
                         "acts": sum(len(itemset) for itemset in pattern), "support": support,
                         "support_elsewhere": elsewhere, "lift": support / max(elsewhere, 0.01)})
    return pd.DataFrame(rows).sort_values(["offense", "lift"], ascending=[True, False])


def holdout_test(sequences, target, cases):
    """Train on decisions before HOLDOUT_FROM_YEAR and test on the rest.

    Returns the scores and every test prediction.
    """
    years = cases.set_index("doc_id")["year"]
    docs = [doc for doc in target.index if doc in sequences]
    train = [doc for doc in docs if years[doc] < HOLDOUT_FROM_YEAR]
    test = [doc for doc in docs if years[doc] >= HOLDOUT_FROM_YEAR]
    if not train or not test:
        return pd.DataFrame(), pd.DataFrame()
    scores, predictions = [], []
    for name, make in make_models(RULE_SETTINGS).items():
        model = make().fit([sequences[d] for d in train], target[train])
        predicted = model.predict([sequences[d] for d in test])
        scores.append({"model": name, "split": f"train < {HOLDOUT_FROM_YEAR}, test {HOLDOUT_FROM_YEAR}+",
                       "train_decisions": len(train), "test_decisions": len(test),
                       **score(list(target[test]), predicted)})
        predictions += [{"doc_id": d, "model": name, "true": target[d], "predicted": p} for d, p in zip(test, predicted)]
    return pd.DataFrame(scores), pd.DataFrame(predictions)


def evaluate_prediction(acts, cases):
    """RQ3 for every act set and target level: cross-validation and the hold-out test."""
    scores, folds, predictions, final = [], [], [], {}
    for act_set, excluded in ACT_SETS.items():
        sequences = build_sequences(acts[~acts["category"].isin(excluded)], min_distinct=1)
        for level in LEVELS:
            target = prediction_target(cases, MIN_CASES_PER_OFFENSE, docs=sequences.keys(), level=level)
            docs = list(target.index)
            setting = {"acts": act_set, "level": level, "classes": target.nunique()}

            fold_scores = cross_validate([sequences[d] for d in docs], list(target), RULE_SETTINGS, folds=FOLDS, seed=SEED)
            folds.append(fold_scores.assign(**setting))
            summary = fold_scores.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
            summary.columns = ["_".join(column) for column in summary.columns]
            scores.append(summary.reset_index().rename(columns={"accuracy_mean": "accuracy", "macro_f1_mean": "macro_f1"})
                          .assign(split=f"{FOLDS}-fold cross-validation", decisions=len(docs), **setting))

            holdout_scores, holdout_predictions = holdout_test(sequences, target, cases)
            scores.append(holdout_scores.assign(**setting))
            predictions.append(holdout_predictions.assign(**setting))

            if act_set == PROTOTYPE_ACT_SET:
                final[level] = {name: make().fit([sequences[d] for d in docs], list(target))
                                for name, make in make_models(RULE_SETTINGS).items()}
    return pd.concat(scores, ignore_index=True), pd.concat(folds, ignore_index=True), pd.concat(predictions, ignore_index=True), final


def main():
    acts = pd.read_csv(PROCESSED / "acts.csv", dtype={"doc_id": str})
    cases = pd.read_csv(PROCESSED / "cases.csv", dtype={"doc_id": str}, keep_default_na=False)
    crime_acts = crime_act_matches(acts)
    RESULTS.mkdir(exist_ok=True)

    # RQ1 and RQ2 use decisions with at least two different acts.
    sequences = build_sequences(crime_acts)
    summarize_dataset(cases, sequences).to_csv(RESULTS / "dataset_summary.csv")

    patterns = gsp(list(sequences.values()), MIN_SUPPORT, MAX_LENGTH)
    patterns_frame(patterns, len(sequences)).to_csv(RESULTS / "act_patterns.csv", index=False)
    rules = generate_rules(patterns, MIN_CONFIDENCE)
    rules_to_frame(rules).sort_values(["confidence", "lift"], ascending=False).to_csv(
        RESULTS / "act_rules.csv", index=False
    )
    next_act = evaluate(sequences, MIN_SUPPORT, min_confidence=0.0, max_length=MAX_LENGTH, seed=SEED)
    pd.DataFrame([next_act]).to_csv(RESULTS / "next_act_evaluation.csv", index=False)

    # RQ1 within each offense, on the criminal acts.
    target = prediction_target(cases, MIN_CASES_PER_OFFENSE, docs=sequences.keys())
    by_offense = patterns_by_offense(sequences, target, min_decisions=MIN_CASES_PER_OFFENSE,
                                     min_support=0.25, max_length=MAX_LENGTH)
    by_offense.to_csv(RESULTS / "act_patterns_by_offense.csv", index=False)

    # RQ3: every convicted decision with at least one act.
    scores, folds, predictions, final_models = evaluate_prediction(acts, cases)
    scores.to_csv(RESULTS / "offense_prediction.csv", index=False)
    folds.to_csv(RESULTS / "offense_prediction_folds.csv", index=False)
    predictions.to_csv(RESULTS / "offense_holdout_predictions.csv", index=False)
    for level, models in final_models.items():
        rules_to_frame(models["sequential rules"].rules).to_csv(RESULTS / f"offense_rules_{level}.csv", index=False)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"levels": final_models, "act_set": PROTOTYPE_ACT_SET, "excluded": ACT_SETS[PROTOTYPE_ACT_SET]}, MODEL_PATH)

    print(f"{len(cases):,} decisions; {len(sequences):,} with 2+ distinct criminal acts")
    print(f"\nRQ1: {len(patterns):,} frequent patterns (support >= {MIN_SUPPORT})")
    print(patterns_frame(patterns, len(sequences)).query("acts >= 2").head(12).to_string(index=False))
    print("\nRQ1 by offense (most distinctive 2+ act patterns):")
    top = by_offense[by_offense["acts"] >= 2].groupby("offense").head(4)
    print(top[["offense", "pattern", "support", "support_elsewhere", "lift"]].round(2).to_string(index=False))
    print(f"\nRQ2: {len(rules):,} rules with confidence >= {MIN_CONFIDENCE}; next-act evaluation:")
    print({key: round(value, 3) if isinstance(value, float) else value for key, value in next_act.items()})
    print("\nRQ3: offense prediction")
    columns = ["acts", "level", "classes", "split", "model", "accuracy", "macro_f1"]
    print(scores[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
