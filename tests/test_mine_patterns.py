"""Tests for GSP mining, sequential rules, next-offense prediction and evaluation.

Every expected number is worked out by hand in the comments.
"""

import math

import pytest

from mine_patterns import (
    evaluate,
    evaluate_split,
    format_pattern,
    generate_candidates,
    generate_rules,
    gsp,
    hit_at_k,
    join_patterns,
    most_frequent_offenses,
    precision_at_k,
    predict_next,
    rules_to_frame,
    sequence_contains,
    split_by_doc,
    support,
    to_pattern,
)

# Small database used by several tests. Supports worked out by hand:
#   <{A}> 4/4, <{B}> 4/4, <{C}> 2/4
#   <{A},{B}> 3/4 (S1, S2, S3)     <{A},{C}> 2/4 (S2, S3)
#   <{C},{B}> 2/4 (S2, S3)         <{A},{C},{B}> 2/4 (S2, S3)
#   everything else is in at most 1 of 4, e.g. <{B},{A}> only in S4,
#   <{A, B}> only in S3.
FOUR_SEQUENCES = [
    [{"A"}, {"B"}],  # S1
    [{"A"}, {"C"}, {"B"}],  # S2
    [{"A", "B"}, {"C"}, {"B"}],  # S3
    [{"B"}, {"A"}],  # S4
]

A = (("A",),)
B = (("B",),)
C = (("C",),)
A_B = (("A",), ("B",))
A_C = (("A",), ("C",))
C_B = (("C",), ("B",))
A_C_B = (("A",), ("C",), ("B",))

# --- containment and support -------------------------------------------------


def test_itemset_ab_contains_a():
    assert sequence_contains([{"A", "B"}], [{"A"}])


def test_itemset_a_does_not_contain_ab():
    assert not sequence_contains([{"A"}], [{"A", "B"}])


def test_order_matters():
    sequence = [{"B"}, {"A"}]
    assert sequence_contains(sequence, [{"B"}, {"A"}])
    assert not sequence_contains(sequence, [{"A"}, {"B"}])


def test_items_of_one_pattern_itemset_must_be_in_one_sequence_itemset():
    # A and B happen in different sentences, so <{A, B}> is not there.
    assert not sequence_contains([{"A"}, {"B"}], [{"A", "B"}])


def test_gaps_between_matched_itemsets_are_allowed():
    assert sequence_contains([{"A"}, {"B"}, {"C"}], [{"A"}, {"C"}])


def test_two_pattern_itemsets_cannot_share_one_sequence_itemset():
    # <{A}, {B}> needs B in a LATER sentence than A.
    assert not sequence_contains([{"A", "B"}], [{"A"}, {"B"}])


def test_support_of_a_then_b_in_three_of_four_sequences():
    sequences = [
        [{"A"}, {"B"}],
        [{"A"}, {"C"}, {"B"}],
        [{"A", "B"}, {"C"}, {"B"}],
        [{"B"}, {"A"}],
    ]
    assert support([{"A"}, {"B"}], sequences) == 0.75


def test_support_counts_each_sequence_once():
    # A appears twice in the first sequence but that sequence counts once.
    sequences = [[{"A"}, {"B"}, {"A"}], [{"C"}, {"D"}]]
    assert support([{"A"}], sequences) == 0.5


def test_to_pattern_sorts_items_inside_each_itemset():
    assert to_pattern([{"THEFT", "ROBBERY"}, {"HOMICIDE"}]) == (
        ("ROBBERY", "THEFT"),
        ("HOMICIDE",),
    )


def test_format_pattern():
    pattern = (("ROBBERY", "THEFT"), ("HOMICIDE",))
    assert format_pattern(pattern) == "<{ROBBERY, THEFT}, {HOMICIDE}>"


# --- GSP candidate generation ---------------------------------------------------


def test_level_two_candidates_from_two_items():
    # Each pair of frequent items gives "x then y" (also "x then x") and,
    # for two different items, "x and y in the same sentence".
    candidates = generate_candidates({A, B})
    assert candidates == {
        (("A",), ("A",)),
        (("A",), ("B",)),
        (("B",), ("A",)),
        (("B",), ("B",)),
        (("A", "B"),),
    }


def test_join_adds_a_new_itemset_when_the_last_item_stood_alone():
    # <{A,B}> without A is <{B}>; <{B},{C}> without C is <{B}>: they join.
    assert join_patterns((("A", "B"),), (("B",), ("C",))) == (("A", "B"), ("C",))


def test_join_grows_the_last_itemset_when_the_last_item_shared_one():
    # <{A},{B}> without A is <{B}>; <{B,C}> without C is <{B}>: they join.
    assert join_patterns((("A",), ("B",)), (("B", "C"),)) == (("A",), ("B", "C"))


def test_join_returns_none_when_the_middles_differ():
    assert join_patterns((("A",), ("B",)), (("C",), ("D",))) is None


def test_candidate_with_an_infrequent_subsequence_is_pruned():
    # <{A},{B}> and <{B},{C}> join into <{A},{B},{C}>, but its subsequence
    # <{A},{C}> is not frequent, so it cannot be frequent either.
    assert generate_candidates({A_B, (("B",), ("C",))}) == set()


def test_candidate_is_kept_when_all_subsequences_are_frequent():
    frequent = {A_B, (("B",), ("C",)), A_C}
    assert generate_candidates(frequent) == {(("A",), ("B",), ("C",))}


# --- GSP mining -------------------------------------------------------------------


def test_gsp_on_four_sequences_at_half_support():
    assert gsp(FOUR_SEQUENCES, min_support=0.5) == {
        A: 1.0,
        B: 1.0,
        C: 0.5,
        A_B: 0.75,
        A_C: 0.5,
        C_B: 0.5,
        A_C_B: 0.5,
    }


def test_gsp_finds_patterns_with_two_offenses_in_one_sentence():
    # Hand count, min_support 2/3 (2 of 3 sequences):
    #   <{A}> 3, <{B}> 2, <{C}> 3, <{A},{C}> 3, <{B},{C}> 2, <{A,B}> 2,
    #   <{A,B},{C}> 2 (U1, U2). D is in only one sequence.
    sequences = [
        [{"A", "B"}, {"C"}],  # U1
        [{"A", "B"}, {"D"}, {"C"}],  # U2
        [{"A"}, {"C"}],  # U3
    ]
    result = gsp(sequences, min_support=2 / 3)
    assert result == {
        A: pytest.approx(1.0),
        B: pytest.approx(2 / 3),
        C: pytest.approx(1.0),
        A_C: pytest.approx(1.0),
        (("B",), ("C",)): pytest.approx(2 / 3),
        (("A", "B"),): pytest.approx(2 / 3),
        (("A", "B"), ("C",)): pytest.approx(2 / 3),
    }


def test_gsp_min_support_fraction_has_no_rounding_trouble():
    # 0.3 * 10 is 3.0000000000000004 in floating point; 3 of 10 must still pass.
    sequences = [[{"X"}, {"Y"}]] * 3 + [[{"Y"}, {"Z"}]] * 7
    result = gsp(sequences, min_support=0.3)
    assert result[(("X",),)] == pytest.approx(0.3)
    assert result[(("X",), ("Y",))] == pytest.approx(0.3)


def test_gsp_max_length_limits_the_number_of_items():
    assert gsp(FOUR_SEQUENCES, min_support=0.5, max_length=1) == {A: 1.0, B: 1.0, C: 0.5}
    assert A_C_B not in gsp(FOUR_SEQUENCES, min_support=0.5, max_length=2)


def test_gsp_accepts_a_dict_of_sequences():
    by_doc = {f"GR_{i}": sequence for i, sequence in enumerate(FOUR_SEQUENCES)}
    assert gsp(by_doc, min_support=0.5) == gsp(FOUR_SEQUENCES, min_support=0.5)


def test_gsp_on_empty_database_finds_nothing():
    assert gsp([], min_support=0.5) == {}


@pytest.mark.parametrize("bad_value", [0, -0.1, 1.5])
def test_gsp_rejects_min_support_outside_zero_to_one(bad_value):
    with pytest.raises(ValueError):
        gsp(FOUR_SEQUENCES, min_support=bad_value)


def test_gsp_matches_brute_force_counting():
    # Cross-check against counting every possible pattern directly, so a
    # mistake in the join or the pruning (a missed pattern) would show up.
    sequences = [
        [{"A", "B"}, {"C"}, {"A"}],
        [{"A"}, {"B", "C"}],
        [{"B"}, {"A", "C"}, {"B"}],
        [{"A", "C"}, {"B"}],
        [{"C"}, {"A", "B"}],
    ]
    min_support = 0.4
    expected = {}
    all_patterns = set()
    for sequence in sequences:
        all_patterns.update(_every_pattern_in(sequence))
    for pattern in all_patterns:
        value = support(pattern, sequences)
        if value >= min_support:
            expected[pattern] = value
    assert gsp(sequences, min_support=min_support) == expected


def _every_pattern_in(sequence):
    """All patterns contained in one sequence (fine for tiny sequences only)."""
    from itertools import combinations

    patterns = {()}
    for itemset in sequence:
        items = sorted(itemset)
        new_patterns = set()
        for size in range(1, len(items) + 1):
            for chosen in combinations(items, size):
                for earlier in patterns:
                    new_patterns.add(earlier + (chosen,))
        patterns |= new_patterns
    patterns.discard(())
    return patterns


# --- sequential rules -----------------------------------------------------------


def test_rules_from_the_four_sequences():
    # From the frequent patterns at 0.5 (see FOUR_SEQUENCES):
    #   A => B:    support .75, confidence .75/1  = .75, lift .75/(1*1)   = .75
    #   A => C:    support .5,  confidence .5/1   = .5,  lift .5/(1*.5)   = 1
    #   C => B:    support .5,  confidence .5/.5  = 1,   lift .5/(.5*1)   = 1
    #   A => C,B:  support .5,  confidence .5/1   = .5,  lift .5/(1*.5)   = 1
    #   A,C => B:  support .5,  confidence .5/.5  = 1,   lift .5/(.5*1)   = 1
    rules = generate_rules(gsp(FOUR_SEQUENCES, min_support=0.5))
    found = set()
    for rule in rules:
        found.add((rule.antecedent, rule.consequent, rule.support, rule.confidence, rule.lift))
    assert found == {
        (A, B, 0.75, 0.75, 0.75),
        (A, C, 0.5, 0.5, 1.0),
        (C, B, 0.5, 1.0, 1.0),
        (A, C_B, 0.5, 0.5, 1.0),
        (A_C, B, 0.5, 1.0, 1.0),
    }


def test_rule_confidence_and_lift_formulas():
    # X in 50% of decisions, Y in 40%, "X then Y" in 30%.
    # confidence = .3 / .5 = .6 ; lift = .3 / (.5 * .4) = 1.5
    X = (("X",),)
    Y = (("Y",),)
    patterns = {X: 0.5, Y: 0.4, (("X",), ("Y",)): 0.3}
    [rule] = generate_rules(patterns)
    assert rule.antecedent == X
    assert rule.consequent == Y
    assert rule.support == pytest.approx(0.3)
    assert rule.confidence == pytest.approx(0.6)
    assert rule.lift == pytest.approx(1.5)


def test_offenses_in_the_same_sentence_give_no_rule():
    # <{A, B}> says A and B happen together, not that one follows the other.
    patterns = {A: 1.0, B: 1.0, (("A", "B"),): 0.5}
    assert generate_rules(patterns) == []


def test_min_confidence_filters_rules():
    rules = generate_rules(gsp(FOUR_SEQUENCES, min_support=0.5), min_confidence=0.8)
    found = set()
    for rule in rules:
        found.add((rule.antecedent, rule.consequent))
    assert found == {(C, B), (A_C, B)}


def test_rules_are_sorted_by_confidence_then_lift():
    rules = generate_rules(gsp(FOUR_SEQUENCES, min_support=0.5))
    confidences = [rule.confidence for rule in rules]
    assert confidences == sorted(confidences, reverse=True)
    assert rules[-1].antecedent == A and rules[-1].confidence == 0.5


def test_rules_to_frame_is_readable():
    frame = rules_to_frame(generate_rules(gsp(FOUR_SEQUENCES, min_support=0.5)))
    assert list(frame.columns) == ["antecedent", "consequent", "support", "confidence", "lift"]
    assert "<{A}, {C}>" in set(frame["antecedent"])
    assert len(frame) == 5


# --- next-offense prediction ----------------------------------------------------


@pytest.fixture
def four_sequence_rules():
    return generate_rules(gsp(FOUR_SEQUENCES, min_support=0.5))


def test_predict_after_a(four_sequence_rules):
    # Rules with X = <{A}>: A => B (.75), A => C (.5), A => C,B (.5).
    # B's best rule has .75, C's best has .5.
    predictions = predict_next([{"A"}], four_sequence_rules, top_k=3)
    assert [p.offense for p in predictions] == ["B", "C"]
    assert [p.score for p in predictions] == [0.75, 0.5]
    assert [p.source for p in predictions] == ["rule", "rule"]


def test_predict_respects_top_k(four_sequence_rules):
    predictions = predict_next([{"A"}], four_sequence_rules, top_k=1)
    assert [p.offense for p in predictions] == ["B"]


def test_predict_skips_offenses_already_seen_and_reports_the_rule(four_sequence_rules):
    # After A then C, the rules A,C => B and C => B both say B with
    # confidence 1. C itself is already seen, so it is not suggested again.
    predictions = predict_next([{"A"}, {"C"}], four_sequence_rules, top_k=3)
    assert [p.offense for p in predictions] == ["B"]
    assert predictions[0].score == 1.0
    assert predictions[0].rule.antecedent == A_C


def test_predict_can_keep_offenses_already_seen(four_sequence_rules):
    predictions = predict_next([{"A"}, {"C"}], four_sequence_rules, top_k=3, exclude_observed=False)
    assert [p.offense for p in predictions] == ["B", "C"]


def test_predict_returns_nothing_when_no_rule_fires(four_sequence_rules):
    assert predict_next([{"D"}], four_sequence_rules, top_k=3) == []


def test_predict_fills_empty_slots_from_the_fallback_list(four_sequence_rules):
    # C => B fires. Then the fallback list adds A; B is already predicted
    # and C was already seen.
    predictions = predict_next([{"C"}], four_sequence_rules, top_k=3, fallback=["A", "B", "C"])
    assert [p.offense for p in predictions] == ["B", "A"]
    assert [p.source for p in predictions] == ["rule", "baseline"]
    assert predictions[1].rule is None


def test_most_frequent_offenses_ranks_by_support_then_name():
    # A and B are in all 4 sequences, C in 2.
    assert most_frequent_offenses(FOUR_SEQUENCES) == ["A", "B", "C"]


# --- evaluation -----------------------------------------------------------------


def test_hit_at_k():
    assert hit_at_k(["A", "B"], {"B"}, k=2) == 1.0
    assert hit_at_k(["A", "B"], {"B"}, k=1) == 0.0


def test_precision_at_k_divides_by_k_even_with_fewer_predictions():
    assert precision_at_k(["B"], {"B"}, k=2) == 0.5
    assert precision_at_k(["A", "B", "C"], {"B", "C"}, k=3) == pytest.approx(2 / 3)
    assert precision_at_k([], {"A"}, k=3) == 0.0


def test_split_by_doc_keeps_each_decision_on_one_side():
    sequences = {f"GR_{i:03d}": [{"A"}, {"B"}] for i in range(10)}
    train, test = split_by_doc(sequences, test_fraction=0.2, seed=7)
    assert len(test) == 2
    assert len(train) == 8
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(sequences)


def test_split_by_doc_is_repeatable_with_the_same_seed():
    sequences = {f"GR_{i:03d}": [{"A"}, {"B"}] for i in range(10)}
    assert split_by_doc(sequences, 0.3, seed=1) == split_by_doc(sequences, 0.3, seed=1)


def test_split_by_doc_puts_at_least_one_decision_on_each_side():
    sequences = {"a": [{"A"}, {"B"}], "b": [{"A"}, {"B"}], "c": [{"A"}, {"B"}]}
    train, test = split_by_doc(sequences, test_fraction=0.1, seed=0)
    assert len(test) == 1
    assert len(train) == 2


def test_evaluate_split_by_hand():
    # Mined on FOUR_SEQUENCES only, min_support .5, top_k 1.
    # Baseline ranking from train: A, B, C.
    #   T1 <{C},{B}>: seen C, hidden B. Rules: C => B, so B: hit.
    #                 Baseline: A (C excluded): miss. Fallback: B: hit.
    #   T2 <{A},{C}>: seen A, hidden C. Rules: B (.75): miss.
    #                 Baseline: B: miss. Fallback: B: miss.
    #   T3 <{D},{A}>: seen D, hidden A. No rule fires: miss.
    #                 Baseline: A: hit. Fallback: A: hit.
    #   T4 <{A,B}>:   one sentence only, nothing to predict from: skipped.
    train = {f"S{i}": sequence for i, sequence in enumerate(FOUR_SEQUENCES, start=1)}
    test = {
        "T1": [{"C"}, {"B"}],
        "T2": [{"A"}, {"C"}],
        "T3": [{"D"}, {"A"}],
        "T4": [{"A", "B"}],
    }
    result = evaluate_split(train, test, min_support=0.5, top_k=1)
    assert result["n_train"] == 4
    assert result["n_test"] == 4
    assert result["n_evaluated"] == 3
    assert result["n_skipped"] == 1
    assert result["n_rules"] == 5
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["rules"] == {"hit_rate": pytest.approx(1 / 3), "precision": pytest.approx(1 / 3)}
    assert result["rules_with_fallback"] == {
        "hit_rate": pytest.approx(2 / 3),
        "precision": pytest.approx(2 / 3),
    }
    assert result["baseline"] == {"hit_rate": pytest.approx(1 / 3), "precision": pytest.approx(1 / 3)}


def test_evaluate_split_with_nothing_to_evaluate_gives_nan():
    train = {"S1": [{"A"}, {"B"}], "S2": [{"A"}, {"B"}]}
    result = evaluate_split(train, {"T1": [{"A", "B"}]}, min_support=0.5)
    assert result["n_evaluated"] == 0
    assert math.isnan(result["rules"]["hit_rate"])


def test_evaluate_splits_mines_and_scores():
    sequences = {}
    for i in range(20):
        sequences[f"GR_{i:03d}"] = FOUR_SEQUENCES[i % 4]
    result = evaluate(sequences, min_support=0.3, test_fraction=0.25, seed=3, top_k=2)
    assert result["n_train"] == 15
    assert result["n_test"] == 5
    assert len(result["test_doc_ids"]) == 5
    for method in ("rules", "rules_with_fallback", "baseline"):
        assert 0.0 <= result[method]["hit_rate"] <= 1.0
        assert 0.0 <= result[method]["precision"] <= 1.0
