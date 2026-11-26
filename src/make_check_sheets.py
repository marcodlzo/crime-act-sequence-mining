"""Make the hand-check sheets the team fills in to measure extraction accuracy (research question 4).

Run from the project root, after build_dataset.py:
    .venv/Scripts/python src/make_check_sheets.py

Writes to labeling/:
  check_acts.csv          200 narrative sentences. Annotators write in `true_acts` the
                          acts the sentence narrates, using the labels in act_labels.csv,
                          separated by "|". Leave it blank when there is none.
  check_verdicts.csv      60 decisions, with their E-Library link. Annotators open the
                          decision, read the Supreme Court's dispositive portion
                          ("WHEREFORE ..."), and write the main offense in `true_offense`
                          (blank if acquitted or no conviction) and yes/no in `true_acquitted`.
  act_labels.csv          the act labels, by category, for annotators
  check_acts_key.csv      what the program found for each sentence. Annotators must not open it.
  check_verdicts_key.csv  what the program found for each decision. Annotators must not open it.

The sheets do not show what the program found, so annotators are not swayed by it.
Refuses to overwrite sheets that already exist, since they may hold the team's work.
"""
from pathlib import Path

import pandas as pd

from analyze import EXCLUDED_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
LABELING = ROOT / "labeling"
SENTENCES_WITH_ACTS = 140
SENTENCES_WITHOUT_ACTS = 60
DECISIONS = 60
SEED = 42


def main():
    if (LABELING / "check_acts.csv").exists():
        raise SystemExit("labeling/check_acts.csv already exists; delete it first if you really want new sheets.")
    sentences = pd.read_csv(PROCESSED / "sentences.csv", dtype={"doc_id": str})
    acts = pd.read_csv(PROCESSED / "acts.csv", dtype={"doc_id": str})
    acts = acts[~acts["category"].isin(EXCLUDED_CATEGORIES)]
    cases = pd.read_csv(PROCESSED / "cases.csv", dtype={"doc_id": str}, keep_default_na=False)

    found = acts.groupby(["doc_id", "sentence_index"])["label"].agg("|".join).rename("found_acts")
    sentences = sentences.join(found, on=["doc_id", "sentence_index"]).fillna({"found_acts": ""})
    with_acts = sentences[sentences["found_acts"] != ""].sample(SENTENCES_WITH_ACTS, random_state=SEED)
    without_acts = sentences[sentences["found_acts"] == ""].sample(SENTENCES_WITHOUT_ACTS, random_state=SEED)
    sample = pd.concat([with_acts, without_acts]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "item_id", range(1, len(sample) + 1))

    decisions = cases.sample(DECISIONS, random_state=SEED).reset_index(drop=True)
    decisions.insert(0, "item_id", range(1, len(decisions) + 1))
    decisions["url"] = "https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/" + decisions["doc_id"]

    LABELING.mkdir(exist_ok=True)
    sample[["item_id", "text"]].assign(true_acts="").to_csv(LABELING / "check_acts.csv", index=False)
    sample[["item_id", "doc_id", "sentence_index", "found_acts"]].to_csv(LABELING / "check_acts_key.csv", index=False)
    decisions[["item_id", "url", "title"]].assign(true_offense="", true_acquitted="").to_csv(
        LABELING / "check_verdicts.csv", index=False
    )
    decisions[["item_id", "doc_id", "final_offenses", "acquitted"]].to_csv(LABELING / "check_verdicts_key.csv", index=False)
    labels = pd.read_csv(ROOT / "data" / "lexicon" / "acts.csv")
    labels = labels[~labels["category"].isin(EXCLUDED_CATEGORIES)]
    labels.groupby(["category", "label"])["alias"].first().reset_index().rename(
        columns={"alias": "example_wording"}
    ).to_csv(LABELING / "act_labels.csv", index=False)
    print(f"Wrote {len(sample)} sentences and {len(decisions)} decisions to {LABELING}")


if __name__ == "__main__":
    main()
