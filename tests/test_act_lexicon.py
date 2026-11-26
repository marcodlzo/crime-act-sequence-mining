import pandas as pd
import pytest

from build_act_lexicon import ACTS_PATH, build_act_lexicon
from extract_offenses import OffenseMatcher, tokenize


@pytest.fixture(scope="module")
def acts():
    return build_act_lexicon()


@pytest.fixture(scope="module")
def matcher(acts):
    return OffenseMatcher(acts)


def test_act_lexicon_has_the_same_columns_as_the_offense_lexicon(acts):
    assert list(acts.columns) == ["alias", "label", "category", "source", "ngram_len"]


def test_every_alias_appears_once(acts):
    assert acts["alias"].is_unique


def test_ngram_len_counts_the_words_the_matcher_sees(acts):
    assert (acts["ngram_len"] == acts["alias"].map(lambda alias: len(tokenize(alias)))).all()


def test_police_procedure_has_its_own_category_so_it_can_be_left_out(acts):
    assert set(acts.loc[acts["label"].isin(["ARREST", "BUY_BUST"]), "category"]) == {"law enforcement"}


@pytest.mark.parametrize(
    "sentence, labels",
    [
        (
            "After a drinking session, an argument ensued and the accused stabbed the victim, who died.",
            ["DRINKING", "ARGUMENT", "STABBING", "VICTIM_DIED"],
        ),
        ("He grabbed her bag and fled.", ["TAKING_PROPERTY", "FLEEING"]),
        ("He removed her shorts and inserted his penis into her vagina.", ["UNDRESSING", "SEXUAL_ASSAULT"]),
        ("The buy-bust team arrested him and frisked him.", ["BUY_BUST", "ARREST", "BODY_SEARCH"]),
        (
            "PO1 Cruz handed the marked money to the accused, who gave him a sachet of shabu.",
            ["MARKED_MONEY", "DRUG_SALE"],
        ),
        ("Three armed men barged into the house and declared a hold-up.", ["ENTERING_DWELLING", "DECLARING_HOLDUP"]),
        ("He poked a knife at her neck and threatened to kill her.", ["THREATENING_WITH_WEAPON", "THREATENING"]),
        ("She falsely represented that she owned the lot and received the payment.", ["DECEIVING", "MONEY_RECEIVED"]),
        (
            "Representing that she is a legitimate recruiter, she offered them jobs in Canada; they paid "
            "placement fees but were never deployed.",
            ["DECEIVING", "PROMISING", "MONEY_RECEIVED", "FAILING_TO_RETURN"],
        ),
    ],
)
def test_acts_are_found_in_order(matcher, sentence, labels):
    assert matcher.labels(sentence) == labels


@pytest.mark.parametrize(
    "sentence",
    [
        "The witness took the witness stand.",
        "The incident took place at night.",
        "The appellants argued that the RTC erred.",
        "The victim sustained three stab wounds.",
        "The argument has no merit.",
        "Lin did not return to school again.",
        "SPO1 Biron, the Blotter Custodian, testified.",
    ],
)
def test_ordinary_or_legal_wording_is_not_read_as_an_act(matcher, sentence):
    assert matcher.labels(sentence) == []


def test_an_injury_found_later_is_set_aside_instead_of_read_as_the_act(matcher):
    labels = matcher.labels("The autopsy found a hacking wound on the right arm.")

    assert "HACKING" not in labels
    assert "NOT_AN_ACT" in labels


def test_the_saved_lexicon_matches_the_code(acts):
    saved = pd.read_csv(ACTS_PATH)

    assert saved["alias"].tolist() == acts["alias"].tolist()
