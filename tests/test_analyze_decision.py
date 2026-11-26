from pathlib import Path

import pytest
from sklearn.linear_model import LogisticRegression

from analyze_decision import DecisionAnalyzer, paragraphs_from_text
from predict_offense import RuleClassifier, _SklearnSequenceModel

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
STAB, FLEE, UNDRESS, ASSAULT = (frozenset({x}) for x in ["STABBING", "FLEEING", "UNDRESSING", "SEXUAL_ASSAULT"])
SEQUENCES = [[STAB, FLEE]] * 6 + [[UNDRESS, ASSAULT]] * 6


def models_for(labels):
    return {
        "logistic": _SklearnSequenceModel(LogisticRegression(max_iter=500)).fit(SEQUENCES, labels),
        "sequential rules": RuleClassifier(min_support=0.2, min_confidence=0.5).fit(SEQUENCES, labels),
    }


@pytest.fixture(scope="module")
def analyzer():
    levels = {
        "group": models_for(["killing"] * 6 + ["sexual"] * 6),
        "offense": models_for(["MURDER"] * 6 + ["RAPE"] * 6),
    }
    return DecisionAnalyzer(levels, excluded={"not an act"})


STORY = "The accused stabbed the victim.\n\nHe then fled.\n\nPolice officers arrested him."


def test_pasted_text_becomes_paragraphs_at_blank_lines():
    paragraphs = paragraphs_from_text("First part.\nStill first.\n\nSecond part.")

    assert [p.text for p in paragraphs] == ["First part. Still first.", "Second part."]
    assert not any(p.quoted for p in paragraphs)


def test_the_acts_come_out_in_the_order_they_are_narrated(analyzer):
    result = analyzer.analyze(paragraphs_from_text(STORY))

    assert [[act["label"] for act in step["acts"]] for step in result["sequence"]] == [
        ["STABBING"], ["FLEEING"], ["ARREST"],
    ]


def test_each_act_carries_its_category_so_police_procedure_can_be_shown_apart(analyzer):
    result = analyzer.analyze(paragraphs_from_text(STORY))

    assert result["sequence"][2]["acts"][0]["category"] == "law enforcement"


def test_each_step_keeps_the_sentence_it_came_from(analyzer):
    result = analyzer.analyze(paragraphs_from_text(STORY))

    assert result["sequence"][0]["sentence"] == "The accused stabbed the victim."


def test_the_offense_and_its_group_are_both_predicted(analyzer):
    prediction = analyzer.analyze(paragraphs_from_text(STORY))["prediction"]

    assert prediction["offense"]["probabilities"][0]["offense"] == "MURDER"
    assert prediction["group"]["probabilities"][0]["offense"] == "killing"
    assert 0.5 < prediction["offense"]["probabilities"][0]["probability"] <= 1.0


def test_the_rule_behind_the_prediction_is_shown(analyzer):
    rule = analyzer.analyze(paragraphs_from_text(STORY))["prediction"]["offense"]["rule"]

    assert rule["offense"] == "MURDER"
    assert "STABBING" in rule["acts"]
    assert rule["confidence"] == 1.0


def test_text_without_any_act_gets_no_prediction(analyzer):
    result = analyzer.analyze(paragraphs_from_text("The court received the records."))

    assert result["sequence"] == []
    assert result["prediction"] is None


def test_a_real_decision_also_reports_its_actual_verdict(analyzer):
    from collect_decisions import extract_paragraphs

    html = next(SAMPLES.glob("elibrary_GR-271154*")).read_bytes()

    result = analyzer.analyze(extract_paragraphs(html))

    assert result["verdict"]["final_offenses"] == ["MURDER"]
    assert result["verdict"]["final_group"] == "killing"


def test_each_act_points_to_the_words_that_matched_it(analyzer):
    step = analyzer.analyze(paragraphs_from_text(STORY))["sequence"][0]
    start, end = step["acts"][0]["span"]

    assert step["sentence"][start:end] == "stabbed"
