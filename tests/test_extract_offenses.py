import pandas as pd
import pytest

from extract_offenses import LEXICON_PATH, OffenseMatcher, find_offenses_in_sentences, tokenize

SMALL_LEXICON = pd.DataFrame(
    {
        "alias": [
            "robbery",
            "robbery with homicide",
            "homicide",
            "murder",
            "estafa",
            "falsification of public documents",
            "illegal recruitment",
            "large scale illegal recruitment",
            "coup d'etat",
        ],
        "label": [
            "ROBBERY",
            "ROBBERY_WITH_HOMICIDE",
            "HOMICIDE",
            "MURDER",
            "ESTAFA",
            "FALSIFICATION",
            "ILLEGAL_RECRUITMENT",
            "ILLEGAL_RECRUITMENT",
            "COUP_DETAT",
        ],
    }
)


@pytest.fixture
def matcher():
    return OffenseMatcher(SMALL_LEXICON)


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Charged with MURDER, not homicide.") == ["charged", "with", "murder", "not", "homicide"]


def test_tokenize_splits_hyphenated_words_so_they_match_spaced_aliases():
    assert tokenize("large-scale") == ["large", "scale"]


def test_tokenize_keeps_an_apostrophe_inside_a_word():
    assert tokenize("a coup d’etat") == ["a", "coup", "d'etat"]


def test_the_longest_alias_wins(matcher):
    assert matcher.labels("He was convicted of robbery with homicide.") == ["ROBBERY_WITH_HOMICIDE"]


def test_a_shorter_alias_still_matches_on_its_own(matcher):
    assert matcher.labels("The robbery happened at night.") == ["ROBBERY"]


def test_offenses_are_returned_in_the_order_they_appear(matcher):
    assert matcher.labels("Estafa through falsification of public documents") == ["ESTAFA", "FALSIFICATION"]


def test_an_offense_named_twice_in_a_sentence_is_listed_once(matcher):
    assert matcher.labels("murder, and then another murder") == ["MURDER"]


def test_a_stage_of_execution_still_matches_the_offense(matcher):
    assert matcher.labels("frustrated murder and attempted homicide") == ["MURDER", "HOMICIDE"]


def test_an_alias_inside_a_longer_word_does_not_match(matcher):
    assert matcher.labels("the murderers fled") == []


def test_hyphenated_text_matches_a_spaced_alias(matcher):
    assert matcher.labels("large-scale illegal recruitment") == ["ILLEGAL_RECRUITMENT"]


def test_find_reports_the_alias_and_its_word_position(matcher):
    [match] = matcher.find("accused of estafa")

    assert match == {"start": 2, "end": 3, "alias": "estafa", "label": "ESTAFA", "char_start": 11, "char_end": 17}


def test_find_offenses_in_sentences_gives_one_row_per_offense(matcher):
    sentences = pd.DataFrame(
        {
            "doc_id": ["GR_001", "GR_001", "GR_002"],
            "sentence_index": [0, 1, 0],
            "text": ["He committed robbery and murder.", "Nothing here.", "It was estafa."],
        }
    )

    matches = find_offenses_in_sentences(sentences, matcher)

    assert matches[["doc_id", "sentence_index", "label"]].values.tolist() == [
        ["GR_001", 0, "ROBBERY"],
        ["GR_001", 0, "MURDER"],
        ["GR_002", 0, "ESTAFA"],
    ]


def test_the_real_lexicon_reads_reckless_imprudence_resulting_in_homicide_as_one_offense():
    matcher = OffenseMatcher(pd.read_csv(LEXICON_PATH))

    assert matcher.labels("convicted of reckless imprudence resulting in homicide") == ["RECKLESS_IMPRUDENCE"]


def test_the_real_lexicon_finds_drug_and_rpc_offenses_together():
    matcher = OffenseMatcher(pd.read_csv(LEXICON_PATH))

    labels = matcher.labels("charged with illegal sale of shabu and illegal possession of firearms")

    assert labels == ["ILLEGAL_SALE_OF_DRUGS", "ILLEGAL_POSSESSION_OF_FIREARMS"]


def test_each_match_gives_the_characters_it_covers_in_the_original_text(matcher):
    text = "He was convicted of Large-Scale Illegal Recruitment and ESTAFA."

    spans = [text[m["char_start"] : m["char_end"]] for m in matcher.find(text)]

    assert spans == ["Large-Scale Illegal Recruitment", "ESTAFA"]
