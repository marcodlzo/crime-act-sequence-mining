from pathlib import Path

import pandas as pd
import pytest

from build_dataset import load_matchers, process_decision

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture(scope="module")
def murder_case():
    html = next(SAMPLES.glob("elibrary_GR-271154*")).read_bytes()
    return process_decision("271154", html, *load_matchers())


def test_sentences_are_numbered_in_reading_order(murder_case):
    indexes = murder_case["sentences"]["sentence_index"].tolist()

    assert indexes == list(range(len(indexes)))


def test_acts_point_to_sentences_of_the_same_decision(murder_case):
    acts = murder_case["acts"]

    assert set(acts["doc_id"]) == {"271154"}
    assert set(acts["sentence_index"]) <= set(murder_case["sentences"]["sentence_index"])


def test_the_stabbing_is_found_before_the_flight(murder_case):
    labels = murder_case["acts"]["label"].tolist()

    assert labels.index("STABBING") < labels.index("FLEEING")


def test_acts_keep_their_category(murder_case):
    assert "category" in murder_case["acts"].columns


def test_the_case_row_has_the_verdict(murder_case):
    case = murder_case["case"]

    assert case["final_offenses"] == "MURDER"
    assert case["acquitted"] is False
    assert case["narrative_sentences"] == len(murder_case["sentences"])
