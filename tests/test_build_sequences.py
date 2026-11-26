"""Tests for turning offense matches into sequences (one itemset per sentence).

Every expected answer here is small enough to check by hand.
"""

import pandas as pd
import pytest

from build_sequences import (
    build_sequence_table,
    build_sequences,
    read_sequence_db,
    table_to_sequences,
    write_sequence_db,
)


def make_matches(rows):
    """Build a matches table from (doc_id, sentence_index, label) tuples."""
    return pd.DataFrame(rows, columns=["doc_id", "sentence_index", "label"])


def test_labels_in_the_same_sentence_form_one_itemset():
    matches = make_matches([
        ("d1", 0, "A"),
        ("d1", 0, "B"),
        ("d1", 1, "C"),
    ])
    assert build_sequences(matches) == {"d1": [frozenset({"A", "B"}), frozenset({"C"})]}


def test_itemsets_follow_sentence_order_not_row_order():
    matches = make_matches([
        ("d1", 5, "C"),
        ("d1", 2, "A"),
        ("d1", 9, "B"),
    ])
    assert build_sequences(matches) == {
        "d1": [frozenset({"A"}), frozenset({"C"}), frozenset({"B"})]
    }


def test_duplicate_rows_in_one_sentence_collapse():
    matches = make_matches([
        ("d1", 0, "A"),
        ("d1", 0, "A"),
        ("d1", 1, "B"),
    ])
    assert build_sequences(matches) == {"d1": [frozenset({"A"}), frozenset({"B"})]}


def test_offense_repeated_in_consecutive_itemsets_is_recorded_once():
    matches = make_matches([
        ("d1", 0, "A"),
        ("d1", 1, "A"),
        ("d1", 2, "B"),
    ])
    assert build_sequences(matches) == {"d1": [frozenset({"A"}), frozenset({"B"})]}


def test_repeat_is_dropped_but_new_offense_in_that_sentence_is_kept():
    matches = make_matches([
        ("d1", 0, "A"),
        ("d1", 1, "A"),
        ("d1", 1, "B"),
    ])
    assert build_sequences(matches) == {"d1": [frozenset({"A"}), frozenset({"B"})]}


def test_a_run_over_three_sentences_counts_once():
    # A is mentioned in sentences 0, 1 and 2 without a break, so it is one
    # mention. The comparison is with the previous sentence as written, not
    # with what was left of it after dropping repeats.
    matches = make_matches([
        ("d1", 0, "A"),
        ("d1", 1, "A"),
        ("d1", 1, "B"),
        ("d1", 2, "A"),
    ])
    assert build_sequences(matches) == {"d1": [frozenset({"A"}), frozenset({"B"})]}


def test_offense_that_returns_after_a_different_offense_is_kept():
    matches = make_matches([
        ("d1", 0, "A"),
        ("d1", 1, "B"),
        ("d1", 2, "A"),
    ])
    assert build_sequences(matches) == {
        "d1": [frozenset({"A"}), frozenset({"B"}), frozenset({"A"})]
    }


def test_sequences_with_fewer_than_two_distinct_offenses_are_dropped():
    matches = make_matches([
        ("only_murder", 0, "MURDER"),
        ("only_murder", 3, "MURDER"),
        ("only_murder", 7, "MURDER"),
        ("kept", 0, "A"),
        ("kept", 1, "B"),
    ])
    assert build_sequences(matches) == {"kept": [frozenset({"A"}), frozenset({"B"})]}


def test_one_sentence_with_two_offenses_is_kept():
    matches = make_matches([("d1", 0, "A"), ("d1", 0, "B")])
    assert build_sequences(matches) == {"d1": [frozenset({"A", "B"})]}


def test_draft_example_gr_001():
    matches = make_matches([
        ("GR_001", 1, "ROBBERY"),
        ("GR_001", 1, "THEFT"),
        ("GR_001", 2, "HOMICIDE"),
        ("GR_001", 4, "FALSIFICATION"),
    ])
    assert build_sequences(matches) == {
        "GR_001": [
            frozenset({"ROBBERY", "THEFT"}),
            frozenset({"HOMICIDE"}),
            frozenset({"FALSIFICATION"}),
        ]
    }


def test_missing_labels_are_ignored():
    matches = make_matches([
        ("d1", 0, "A"),
        ("d1", 1, None),
        ("d1", 2, ""),
        ("d1", 3, "B"),
    ])
    assert build_sequences(matches) == {"d1": [frozenset({"A"}), frozenset({"B"})]}


def test_missing_column_raises_a_clear_error():
    matches = pd.DataFrame({"doc_id": ["d1"], "label": ["A"]})
    with pytest.raises(ValueError, match="sentence_index"):
        build_sequences(matches)


def test_sequence_table_keeps_original_sentence_indices():
    matches = make_matches([
        ("d1", 4, "A"),
        ("d1", 7, "A"),
        ("d1", 7, "B"),
    ])
    table = build_sequence_table(matches)
    assert list(table.columns) == ["doc_id", "sentence_index", "label"]
    assert table.values.tolist() == [["d1", 4, "A"], ["d1", 7, "B"]]


def test_table_to_sequences_groups_rows_by_doc_and_sentence():
    table = make_matches([
        ("d1", 0, "A"),
        ("d1", 0, "B"),
        ("d1", 2, "C"),
        ("d2", 1, "D"),
        ("d2", 3, "E"),
    ])
    assert table_to_sequences(table) == {
        "d1": [frozenset({"A", "B"}), frozenset({"C"})],
        "d2": [frozenset({"D"}), frozenset({"E"})],
    }


def test_sequence_db_csv_round_trip(tmp_path):
    matches = make_matches([
        ("GR_001", 1, "ROBBERY"),
        ("GR_001", 1, "THEFT"),
        ("GR_001", 2, "HOMICIDE"),
        ("GR_002", 0, "THEFT"),
        ("GR_002", 5, "ESTAFA"),
    ])
    table = build_sequence_table(matches)
    path = tmp_path / "sequence_db.csv"

    write_sequence_db(table, path)

    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "doc_id,sentence_index,label"
    reread = read_sequence_db(path)
    assert table_to_sequences(reread) == build_sequences(matches)


def test_read_sequence_db_keeps_doc_ids_as_text(tmp_path):
    # Docket numbers such as "00123" must not turn into the integer 123.
    path = tmp_path / "sequence_db.csv"
    path.write_text("doc_id,sentence_index,label\n00123,0,A\n00123,1,B\n", encoding="utf-8")
    assert table_to_sequences(read_sequence_db(path)) == {
        "00123": [frozenset({"A"}), frozenset({"B"})]
    }


def test_min_distinct_can_keep_decisions_with_a_single_label():
    import pandas as pd
    from build_sequences import build_sequences

    matches = pd.DataFrame({"doc_id": ["1"], "sentence_index": [0], "label": ["STABBING"]})

    assert build_sequences(matches) == {}
    assert build_sequences(matches, min_distinct=1) == {"1": [frozenset({"STABBING"})]}
