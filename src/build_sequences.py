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


def write_sequence_db(table: pd.DataFrame, path) -> None:
    """Save a sequence table as CSV with the header doc_id,sentence_index,label."""
    _check_columns(table)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table[COLUMNS].to_csv(path, index=False, encoding="utf-8")


def read_sequence_db(path) -> pd.DataFrame:
    """Read a sequence database CSV written by write_sequence_db.

    doc_id is read as text so docket-style ids such as "00123" keep their
    leading zeros, and labels such as "NA" are not mistaken for missing values.
    """
    table = pd.read_csv(
        path,
        dtype={"doc_id": str, "label": str},
        keep_default_na=False,
        encoding="utf-8",
    )
    _check_columns(table)
    table["sentence_index"] = table["sentence_index"].astype(int)
    return table[COLUMNS]


# --- helpers ---------------------------------------------------------------


def _check_columns(table: pd.DataFrame) -> None:
    missing = [column for column in COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}; expected {COLUMNS}")


def _clean_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Keep only the three columns, with consistent types and no blank labels."""
    _check_columns(matches)
    clean = matches[COLUMNS].dropna(subset=["label"]).copy()
    clean["label"] = clean["label"].astype(str).str.strip()
    clean = clean[clean["label"] != ""]
    clean["doc_id"] = clean["doc_id"].astype(str)
    clean["sentence_index"] = clean["sentence_index"].astype(int)
    return clean


def _sentence_itemsets(doc_rows: pd.DataFrame) -> list[tuple[int, frozenset[str]]]:
    """One (sentence_index, labels) pair per sentence, in sentence order."""
    itemsets = []
    for sentence_index, sentence_rows in doc_rows.groupby("sentence_index", sort=True):
        itemsets.append((int(sentence_index), frozenset(sentence_rows["label"])))
    return itemsets


def _drop_consecutive_repeats(
    itemsets: list[tuple[int, frozenset[str]]],
) -> list[tuple[int, frozenset[str]]]:
    """Remove each label that was already in the previous sentence.

    We compare with the previous sentence as written, not with what is left
    of it after trimming. So for A / A,B / A the second and third mentions of
    A are one continuous mention, and the result is {A}, {B}. A sentence that
    loses all its labels this way is dropped.
    """
    kept = []
    previous_labels = frozenset()
    for sentence_index, labels in itemsets:
        new_labels = labels - previous_labels
        if new_labels:
            kept.append((sentence_index, new_labels))
        previous_labels = labels
    return kept


def _count_distinct_offenses(itemsets: list[tuple[int, frozenset[str]]]) -> int:
    distinct = set()
    for _, labels in itemsets:
        distinct.update(labels)
    return len(distinct)


def _rows_to_table(rows: list[tuple[str, int, str]]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=COLUMNS)
    table["sentence_index"] = table["sentence_index"].astype(int)
    return table
