import pandas as pd
import pytest

from predict_offense import OTHER, RuleClassifier, act_features, prediction_target

A, B, C = frozenset({"A"}), frozenset({"B"}), frozenset({"C"})


def test_features_mark_each_act_that_occurs():
    assert act_features([A, B])["A"] == 1
    assert act_features([A, B])["B"] == 1


def test_features_mark_an_act_that_comes_before_another():
    features = act_features([A, B])

    assert features["A>B"] == 1
    assert "B>A" not in features


def test_acts_in_the_same_sentence_have_no_order():
    features = act_features([frozenset({"A", "B"})])

    assert "A>B" not in features and "B>A" not in features


def test_order_counts_across_sentences_that_are_not_next_to_each_other():
    assert act_features([A, B, C])["A>C"] == 1


CASES = pd.DataFrame(
    {
        "doc_id": ["1", "2", "3", "4", "5", "6"],
        "final_offenses": ["MURDER", "MURDER|THEFT", "RAPE", "RAPE", "ESTAFA", ""],
        "acquitted": [False, False, False, False, False, False],
    }
)


def test_the_target_is_the_first_offense_of_the_verdict():
    target = prediction_target(CASES, min_cases=1)

    assert target.loc["2"] == "MURDER"


def test_cases_without_a_verdict_offense_are_left_out():
    assert "6" not in prediction_target(CASES, min_cases=1).index


def test_acquittals_are_left_out():
    acquitted = CASES.assign(acquitted=[True, False, False, False, False, False])

    assert "1" not in prediction_target(acquitted, min_cases=1).index


def test_rare_offenses_are_grouped_as_other():
    target = prediction_target(CASES, min_cases=2)

    assert target.loc["5"] == OTHER
    assert target.loc["3"] == "RAPE"


STAB, FLEE, UNDRESS, ASSAULT = (frozenset({x}) for x in ["STABBING", "FLEEING", "UNDRESSING", "SEXUAL_ASSAULT"])
TRAIN_SEQUENCES = [[STAB, FLEE]] * 4 + [[UNDRESS, ASSAULT]] * 4 + [[FLEE]] * 2
TRAIN_LABELS = ["MURDER"] * 4 + ["RAPE"] * 4 + ["THEFT"] * 2


@pytest.fixture(scope="module")
def classifier():
    return RuleClassifier(min_support=0.2, min_confidence=0.5).fit(TRAIN_SEQUENCES, TRAIN_LABELS)


def test_rule_classifier_predicts_from_the_acts(classifier):
    assert classifier.predict([[STAB, FLEE], [UNDRESS, ASSAULT]]) == ["MURDER", "RAPE"]


def test_rule_classifier_falls_back_to_the_most_common_offense(classifier):
    assert classifier.predict([[frozenset({"DRINKING"})]]) == ["MURDER"]


def test_rule_classifier_explains_a_prediction_with_its_rule(classifier):
    rule = classifier.explain([STAB, FLEE])

    assert rule.consequent == (("=MURDER",),)
    assert rule.confidence == 1.0


def test_cross_validate_scores_every_model_in_every_fold():
    from predict_offense import cross_validate

    results = cross_validate(TRAIN_SEQUENCES * 2, TRAIN_LABELS * 2, {"min_support": 0.2}, folds=2)

    assert sorted(results["model"].unique()) == ["logistic", "majority", "sequential rules"]
    assert len(results) == 3 * 2
    assert results["accuracy"].between(0, 1).all()


def test_offenses_are_grouped_by_the_kind_of_crime():
    from predict_offense import offense_group

    assert offense_group("HOMICIDE") == offense_group("MURDER") == "killing"
    assert offense_group("ILLEGAL_POSSESSION_OF_DRUGS") == "drugs"
    assert offense_group("BIGAMY") == "other"


def test_the_target_can_be_the_offense_group():
    target = prediction_target(CASES, min_cases=1, level="group")

    assert target.loc["1"] == "killing"
    assert target.loc["3"] == "sexual"


def test_rare_classes_are_counted_among_the_decisions_kept():
    target = prediction_target(CASES, min_cases=2, docs=["1", "2", "3"])

    # Among decisions 1 to 3, RAPE has one decision, so it becomes OTHER.
    assert target.to_dict() == {"1": "MURDER", "2": "MURDER", "3": OTHER}


def test_ranking_rules_by_lift_lets_a_rare_offense_win():
    sequences = [[STAB]] * 8 + [[STAB, UNDRESS]] * 2
    labels = ["MURDER"] * 9 + ["RAPE"]
    # <STABBING> => MURDER has confidence 0.9 and lift 1.0; <UNDRESSING> => RAPE has
    # confidence 0.5 but lift 5.0, since RAPE is rare.
    by_lift = RuleClassifier(min_support=0.1, min_confidence=0.3, rank_by="lift").fit(sequences, labels)

    assert by_lift.predict([[STAB, UNDRESS]]) == ["RAPE"]
