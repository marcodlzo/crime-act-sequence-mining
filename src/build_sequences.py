"""Build offense sequences from per-sentence offense matches.

Dependencies: pandas only (3.1.1 in this project's venv). No pattern-mining
library is used here.

Input is a "matches" table with one row per offense label found in one
sentence of the court's account of the facts:

    doc_id, sentence_index, label

Output is, for every decision d, a sequence S_d = <X1, X2, ..., Xn> where each
Xi is the set of offense labels found in one sentence, in sentence order.

Rules from the paper draft:
1. Offenses found in the same sentence form one itemset.
2. An offense repeated in consecutive itemsets is recorded once. We compare
   each sentence with the previous sentence that mentioned any offense, so
   sentences with no offense do not break a run.
3. Sequences with fewer than two distinct offenses are discarded, because a
   single offense cannot be followed by anything.

The sequence database is saved in the same long format as the input
(doc_id, sentence_index, label), with the rules above already applied.
"""

from pathlib import Path

import pandas as pd

COLUMNS = ["doc_id", "sentence_index", "label"]
MIN_DISTINCT_OFFENSES = 2


def build_sequence_table(matches: pd.DataFrame, min_distinct: int = MIN_DISTINCT_OFFENSES) -> pd.DataFrame:
    """Apply the three sequence rules and return the kept rows.

    The result has the columns doc_id, sentence_index, label, sorted by
    document, then sentence, then label. Original sentence indices are kept
    so a pattern can be traced back to the sentence it came from.

    `min_distinct` is the fewest distinct labels a kept decision must have.
    Pattern mining needs 2; predicting an offense from the acts can use 1.
    """
    clean = _clean_matches(matches)
    rows = []
    for doc_id, doc_rows in clean.groupby("doc_id", sort=True):
        itemsets = _sentence_itemsets(doc_rows)
        kept = _drop_consecutive_repeats(itemsets)
        if _count_distinct_offenses(kept) < min_distinct:
            continue
        for sentence_index, labels in kept:
            for label in sorted(labels):
                rows.append((str(doc_id), int(sentence_index), label))
    return _rows_to_table(rows)


def table_to_sequences(table: pd.DataFrame) -> dict[str, list[frozenset[str]]]:
    """Group a sequence table into {doc_id: [itemset, itemset, ...]}.

    Rows that share a doc_id and sentence_index become one itemset. This does
    not re-apply the rules; use it on a table that already went through
    build_sequence_table (or was read back with read_sequence_db).
    """
    _check_columns(table)
    sequences = {}
    for doc_id, doc_rows in table.groupby("doc_id", sort=True):
        itemsets = []
        for _, sentence_rows in doc_rows.groupby("sentence_index", sort=True):
            itemsets.append(frozenset(sentence_rows["label"]))
        sequences[str(doc_id)] = itemsets
    return sequences


def build_sequences(matches: pd.DataFrame, min_distinct: int = MIN_DISTINCT_OFFENSES) -> dict[str, list[frozenset[str]]]:
    """Matches table in, {doc_id: sequence of itemsets} out."""
    return table_to_sequences(build_sequence_table(matches, min_distinct))


