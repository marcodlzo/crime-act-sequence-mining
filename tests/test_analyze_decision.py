from pathlib import Path

import pytest
from sklearn.linear_model import LogisticRegression

from analyze_decision import DecisionAnalyzer, paragraphs_from_text, rule_evidence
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
    assert rule["evidence"] == [{"step": 0, "acts": ["STABBING"]}, {"step": 1, "acts": ["FLEEING"]}]
    assert rule["confidence"] == 1.0


def test_acts_that_a_rule_needs_in_one_sentence_stay_together():
    sequence = [{"FLEEING"}, {"VICTIM_DIED"}, {"VICTIM_DIED", "STABBING"}, {"ARREST"}, {"FLEEING"}]

    evidence = rule_evidence(sequence, (("VICTIM_DIED", "STABBING"), ("FLEEING",)))

    assert evidence == [{"step": 2, "acts": ["STABBING", "VICTIM_DIED"]}, {"step": 4, "acts": ["FLEEING"]}]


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


def test_a_prediction_under_half_probability_is_marked_as_unsure(analyzer):
    sure = analyzer.analyze(paragraphs_from_text(STORY))["prediction"]["group"]
    unsure = analyzer.analyze(paragraphs_from_text("The accused stabbed the victim.\n\nHe then undressed her."))["prediction"]["group"]

    assert sure["sure"] is True
    assert unsure["sure"] is (unsure["probabilities"][0]["probability"] >= 0.5)


def verdict_of(analyzer, ruling):
    return analyzer.analyze(paragraphs_from_text(STORY + "\n\n" + ruling + "\n\nSO ORDERED."))["verdict"]


def test_an_acquittal_is_read_even_when_the_reversed_ruling_had_affirmed_a_conviction(analyzer):
    verdict = verdict_of(analyzer, "WHEREFORE, the Decision of the Court of Appeals, which in turn affirmed the judgment finding the "
                                   "accused guilty beyond reasonable doubt of murder, is REVERSED and SET ASIDE. The accused is ACQUITTED.")

    assert verdict["acquitted"] is True
    assert verdict["final_offenses"] == []
    assert verdict["final_group"] is None


def test_an_acquittal_on_one_count_keeps_the_conviction_the_court_affirms(analyzer):
    verdict = verdict_of(analyzer, "WHEREFORE, the Decision is AFFIRMED with MODIFICATION. The accused is found GUILTY of homicide. "
                                   "The accused is ACQUITTED of murder in the other case.")

    assert verdict["acquitted"] is False
    assert "HOMICIDE" in verdict["final_offenses"]


def test_a_ruling_that_enters_a_judgment_acquitting_the_accused_is_read(analyzer):
    verdict = verdict_of(analyzer, "ACCORDINGLY, the Motion is GRANTED. The earlier Decision is REVERSED and SET ASIDE, and a new one is "
                                   "entered ACQUITTING the accused.")

    assert verdict["acquitted"] is True


def test_a_release_order_after_the_acquittal_does_not_hide_it(analyzer):
    verdict = verdict_of(analyzer, "ACCORDINGLY, the Petition is GRANTED. The Decision convicting petitioner of estafa is REVERSED. "
                                   "Petitioner is ACQUITTED.\n\nAccordingly, petitioner is ORDERED IMMEDIATELY RELEASED.")

    assert verdict["acquitted"] is True
    assert verdict["final_offenses"] == []


def test_a_ruling_that_opens_with_for_these_reasons_is_read(analyzer):
    verdict = verdict_of(analyzer, "FOR THESE REASONS, the appeal is DISMISSED. The accused is found GUILTY beyond reasonable doubt of robbery.")

    assert verdict["final_offenses"] == ["ROBBERY"]


def test_a_conviction_of_a_co_accused_is_kept_when_the_appellant_is_acquitted(analyzer):
    verdict = verdict_of(analyzer, "FOR THESE REASONS, the Decision is REVERSED and SET ASIDE. The accused-appellant is ACQUITTED. "
                                   "The other accused is found GUILTY beyond reasonable doubt of carnapping.")

    assert verdict["final_offenses"] == ["CARNAPPING"]
