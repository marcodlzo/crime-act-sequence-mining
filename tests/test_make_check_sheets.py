import pandas as pd
import pytest

import make_check_sheets
from make_check_sheets import check_matches_sheets, draw_samples

SENTENCES = pd.DataFrame({
    "doc_id": [str(n // 4) for n in range(20)],
    "sentence_index": [n % 4 for n in range(20)],
    "text": [f"Sentence {n}." for n in range(20)],
})
ACTS = pd.DataFrame({
    "doc_id": [str(n // 4) for n in range(0, 20, 2)] + ["0"],
    "sentence_index": [n % 4 for n in range(0, 20, 2)] + [1],
    "label": ["STABBING"] * 10 + ["ARREST"],
    "category": ["crime"] * 10 + ["law enforcement"],
})
CASES = pd.DataFrame({"doc_id": [str(n) for n in range(10)], "title": [f"People v. {n}" for n in range(10)],
                      "final_offenses": ["MURDER"] * 10, "acquitted": [False] * 10})


@pytest.fixture
def small_sample(monkeypatch):
    monkeypatch.setattr(make_check_sheets, "SENTENCES_WITH_ACTS", 4)
    monkeypatch.setattr(make_check_sheets, "SENTENCES_WITHOUT_ACTS", 2)
    monkeypatch.setattr(make_check_sheets, "DECISIONS", 3)
    return draw_samples(SENTENCES, ACTS, CASES)


def sheets_of(sample, decisions):
    return sample[["item_id", "text"]].assign(true_acts=""), decisions[["item_id", "url", "title"]]


def test_the_draw_is_the_same_every_time(small_sample):
    sample, decisions = small_sample
    again, decisions_again = draw_samples(SENTENCES, ACTS, CASES)

    pd.testing.assert_frame_equal(sample, again)
    pd.testing.assert_frame_equal(decisions, decisions_again)


def test_police_procedure_is_not_among_the_found_acts(small_sample):
    sample, _ = small_sample

    assert not sample["found_acts"].str.contains("ARREST").any()


def test_the_drawn_sample_matches_its_own_sheets(small_sample):
    check_matches_sheets(*small_sample, *sheets_of(*small_sample))


def test_filled_in_answers_do_not_count_as_a_mismatch(small_sample):
    acts_sheet, verdicts_sheet = sheets_of(*small_sample)

    check_matches_sheets(*small_sample, acts_sheet.assign(true_acts="STABBING"), verdicts_sheet)


def test_a_changed_sentence_is_a_mismatch(small_sample):
    acts_sheet, verdicts_sheet = sheets_of(*small_sample)
    acts_sheet.loc[2, "text"] = "Something else."

    with pytest.raises(ValueError, match="check_acts.csv .* item 3"):
        check_matches_sheets(*small_sample, acts_sheet, verdicts_sheet)


def test_a_different_number_of_decisions_is_a_mismatch(small_sample):
    acts_sheet, verdicts_sheet = sheets_of(*small_sample)

    with pytest.raises(ValueError, match="check_verdicts.csv has 2 rows"):
        check_matches_sheets(*small_sample, acts_sheet, verdicts_sheet.head(2))
