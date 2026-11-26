"""Turn every downloaded decision into the tables the analysis uses.

Run from the project root, after collect_all.py, build_lexicon.py and
build_act_lexicon.py:
    .venv/Scripts/python src/build_dataset.py

Reads data/raw/decision_index.csv and the cached pages in data/raw/decisions/.
Writes to data/processed/:
  sentences.csv        doc_id, sentence_index, text: the narrated facts, one sentence per row
  acts.csv             doc_id, sentence_index, label, alias, category: each act found
  offenses.csv         doc_id, sentence_index, label, alias: each offense name found
  cases.csv            one row per decision: its docket, date, the offenses charged,
                       the offenses it was finally decided on, and whether the
                       accused was acquitted. Offense lists are joined with "|".
  skipped.csv          decisions that could not be read, and why
"""
from pathlib import Path

import pandas as pd

from build_act_lexicon import ACTS_PATH
from collect_decisions import CACHE_DIR, extract_paragraphs
from extract_offenses import LEXICON_PATH, OffenseMatcher, find_offenses_in_sentences
from prepare_text import charged_offenses, convictions, narrative_paragraphs, split_sentences

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "raw" / "decision_index.csv"
OUT_DIR = ROOT / "data" / "processed"


def load_matchers():
    """(offense matcher, act matcher, act categories by label)."""
    acts = pd.read_csv(ACTS_PATH)
    return (
        OffenseMatcher(pd.read_csv(LEXICON_PATH)),
        OffenseMatcher(acts),
        dict(zip(acts["label"], acts["category"])),
    )


def process_decision(doc_id, html, offense_matcher, act_matcher, act_categories):
    """The sentences, acts, offenses and verdict of one decision."""
    paragraphs = extract_paragraphs(html)
    texts = [sentence for paragraph in narrative_paragraphs(paragraphs) for sentence in split_sentences(paragraph.text)]
    sentences = pd.DataFrame({"doc_id": doc_id, "sentence_index": range(len(texts)), "text": texts})

    acts = find_offenses_in_sentences(sentences, act_matcher)
    acts["category"] = acts["label"].map(act_categories)
    offenses = find_offenses_in_sentences(sentences, offense_matcher)

    verdict = convictions(paragraphs, offense_matcher)
    case = {
        "doc_id": doc_id,
        "charged": "|".join(charged_offenses(paragraphs, offense_matcher)),
        "final_offenses": "|".join(verdict["final_offenses"]),
        "lower_court_offenses": "|".join(verdict["lower_court_offenses"]),
        "acquitted": verdict["acquitted"],
        "narrative_sentences": len(sentences),
    }
    return {"sentences": sentences, "acts": acts, "offenses": offenses, "case": case}


def main():
    index = pd.read_csv(INDEX_PATH, dtype={"doc_id": str})
    index = index[index["doc_id"].notna() & index["downloaded"].astype(bool)].drop_duplicates("doc_id")
    matchers = load_matchers()

    tables = {"sentences": [], "acts": [], "offenses": []}
    cases, skipped = [], []
    for row in index.itertuples(index=False):
        path = CACHE_DIR / f"elib_{row.doc_id}.html"
        try:
            result = process_decision(row.doc_id, path.read_bytes(), *matchers)
        except Exception as error:  # one unreadable page should not stop the whole run
            skipped.append({"doc_id": row.doc_id, "reason": f"{type(error).__name__}: {error}"})
            continue
        for name in tables:
            tables[name].append(result[name])
        cases.append({**result["case"], "year": row.year, "month": row.month, "docket": row.docket,
                      "title": row.title, "date": row.date})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(OUT_DIR / f"{name}.csv", index=False)
    cases = pd.DataFrame(cases)
    cases.to_csv(OUT_DIR / "cases.csv", index=False)
    pd.DataFrame(skipped, columns=["doc_id", "reason"]).to_csv(OUT_DIR / "skipped.csv", index=False)

    convicted = cases[(cases["final_offenses"] != "") & ~cases["acquitted"]]
    print(f"{len(cases):,} decisions read, {len(skipped):,} skipped")
    print(f"{len(convicted):,} with a conviction, {cases['acquitted'].sum():,} acquittals, "
          f"{(cases['final_offenses'] == '').sum():,} with no offense found in the verdict")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
