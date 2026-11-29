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

The keys are kept off GitHub. To make them again on another computer, without
touching the sheets:
    .venv/Scripts/python src/make_check_sheets.py --keys-only
The same sentences and decisions are drawn again (the draw is seeded) and checked
against the sheets row by row; the keys are written only if every row matches.
"""
import argparse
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


def draw_samples(sentences, acts, cases):
    """The sentences and decisions to check, each with an item_id, in the order of the sheets."""
    acts = acts[~acts["category"].isin(EXCLUDED_CATEGORIES)]
    found = acts.groupby(["doc_id", "sentence_index"])["label"].agg("|".join).rename("found_acts")
    sentences = sentences.join(found, on=["doc_id", "sentence_index"]).fillna({"found_acts": ""})
    with_acts = sentences[sentences["found_acts"] != ""].sample(SENTENCES_WITH_ACTS, random_state=SEED)
    without_acts = sentences[sentences["found_acts"] == ""].sample(SENTENCES_WITHOUT_ACTS, random_state=SEED)
    sample = pd.concat([with_acts, without_acts]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "item_id", range(1, len(sample) + 1))

    decisions = cases.sample(DECISIONS, random_state=SEED).reset_index(drop=True)
    decisions.insert(0, "item_id", range(1, len(decisions) + 1))
    decisions["url"] = "https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/" + decisions["doc_id"]
    return sample, decisions


def check_matches_sheets(sample, decisions, acts_sheet, verdicts_sheet):
    """Raise ValueError unless the drawn sample is exactly the one on the sheets."""
    for name, drawn, sheet, column in [("check_acts.csv", sample, acts_sheet, "text"),
                                       ("check_verdicts.csv", decisions, verdicts_sheet, "url")]:
        if len(drawn) != len(sheet):
            raise ValueError(f"{name} has {len(sheet)} rows, but {len(drawn)} were drawn")
        differ = drawn["item_id"].to_numpy() != sheet["item_id"].to_numpy()
        differ |= drawn[column].astype(str).to_numpy() != sheet[column].astype(str).to_numpy()
        if differ.any():
            first = int(sheet["item_id"][differ.argmax()])
            raise ValueError(f"{name} does not match the drawn sample (first at item {first}); "
                             "the data changed since the sheets were made")


def write_keys(sample, decisions):
    sample[["item_id", "doc_id", "sentence_index", "found_acts"]].to_csv(LABELING / "check_acts_key.csv", index=False)
    decisions[["item_id", "doc_id", "final_offenses", "acquitted"]].to_csv(LABELING / "check_verdicts_key.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keys-only", action="store_true",
                        help="make the keys again for the sheets that already exist, and leave the sheets alone")
    keys_only = parser.parse_args().keys_only
    if not keys_only and (LABELING / "check_acts.csv").exists():
        raise SystemExit("labeling/check_acts.csv already exists; delete it first if you really want new sheets, "
                         "or use --keys-only to make only the keys again.")
    sentences = pd.read_csv(PROCESSED / "sentences.csv", dtype={"doc_id": str})
    acts = pd.read_csv(PROCESSED / "acts.csv", dtype={"doc_id": str})
    cases = pd.read_csv(PROCESSED / "cases.csv", dtype={"doc_id": str}, keep_default_na=False)
    sample, decisions = draw_samples(sentences, acts, cases)

    if keys_only:
        try:
            check_matches_sheets(sample, decisions, pd.read_csv(LABELING / "check_acts.csv"),
                                 pd.read_csv(LABELING / "check_verdicts.csv"))
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(f"Keys not written: {error}")
        write_keys(sample, decisions)
        print(f"Wrote the keys for {len(sample)} sentences and {len(decisions)} decisions to {LABELING}")
        return

    LABELING.mkdir(exist_ok=True)
    sample[["item_id", "text"]].assign(true_acts="").to_csv(LABELING / "check_acts.csv", index=False)
    decisions[["item_id", "url", "title"]].assign(true_offense="", true_acquitted="").to_csv(
        LABELING / "check_verdicts.csv", index=False
    )
    write_keys(sample, decisions)
    labels = pd.read_csv(ROOT / "data" / "lexicon" / "acts.csv")
    labels = labels[~labels["category"].isin(EXCLUDED_CATEGORIES)]
    labels.groupby(["category", "label"])["alias"].first().reset_index().rename(
        columns={"alias": "example_wording"}
    ).to_csv(LABELING / "act_labels.csv", index=False)
    print(f"Wrote {len(sample)} sentences and {len(decisions)} decisions to {LABELING}")


if __name__ == "__main__":
    main()
