import pandas as pd
import pytest

from score_checks import parse_labels, score_acts, score_verdicts


def test_labels_are_read_from_a_bar_separated_cell():
    assert parse_labels(" stabbing | FLEEING ") == {"STABBING", "FLEEING"}


def test_a_blank_cell_means_no_labels():
    assert parse_labels("") == set()
    assert parse_labels(float("nan")) == set()


def test_act_scores_compare_found_and_true_acts_over_all_sentences():
    found = pd.Series(["STABBING|FLEEING", "", "SHOOTING"])
    true = pd.Series(["STABBING", "", "SHOOTING|VICTIM_DIED"])

    scores = score_acts(found, true)

    # Found 3, of which 2 are right; 3 true acts, of which 2 were found.
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 3)
    assert scores["f1"] == pytest.approx(2 / 3)


def test_verdict_accuracy_counts_exact_matches_and_acquittals():
    found = pd.DataFrame({"final_offenses": ["MURDER", "RAPE", ""], "acquitted": [False, False, True]})
    true = pd.DataFrame({"true_offense": ["murder", "acts of lasciviousness", ""], "true_acquitted": ["no", "no", "yes"]})

    scores = score_verdicts(found, true)

    assert scores["offense_accuracy"] == pytest.approx(1 / 2)
    assert scores["acquittal_accuracy"] == 1.0
