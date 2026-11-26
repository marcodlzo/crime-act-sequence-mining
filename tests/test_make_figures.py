import pandas as pd
import pytest

from make_figures import act_frequency, confusion_share

PREDICTIONS = pd.DataFrame(
    {
        "true": ["killing", "killing", "killing", "sexual"],
        "predicted": ["killing", "killing", "sexual", "sexual"],
    }
)


def test_confusion_share_gives_each_true_class_row_as_percentages():
    table = confusion_share(PREDICTIONS)

    assert table.loc["killing", "killing"] == pytest.approx(200 / 3)
    assert table.loc["killing", "sexual"] == pytest.approx(100 / 3)
    assert table.loc["sexual", "sexual"] == pytest.approx(100.0)


def test_confusion_share_lists_every_class_on_both_axes():
    table = confusion_share(PREDICTIONS)

    assert list(table.index) == list(table.columns) == ["killing", "sexual"]


def test_act_frequency_is_the_share_of_decisions_that_narrate_each_act():
    acts = pd.DataFrame({"doc_id": ["1", "1", "2"], "label": ["STABBING", "STABBING", "FLEEING"],
                         "category": ["violence", "violence", "after the crime"]})

    frequency = act_frequency(acts, decisions=4)

    assert frequency.loc["STABBING", "percent"] == 25.0
    assert frequency.loc["FLEEING", "category"] == "after the crime"
