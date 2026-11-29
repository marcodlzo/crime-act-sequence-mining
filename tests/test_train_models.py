import joblib
import pandas as pd
import pytest

from analyze_decision import DecisionAnalyzer
from train_models import LEVELS, save_models, train_models, training_data

# Twelve convicted decisions: six stabbings that end in murder, six sexual
# assaults that end in rape. Decision 13 is an acquittal and 14 has no act.
STAB_DOCS = [str(n) for n in range(1, 7)]
RAPE_DOCS = [str(n) for n in range(7, 13)]


def act_rows(doc, labels, category="crime"):
    return [{"doc_id": doc, "sentence_index": i, "label": label, "alias": label.lower(), "category": category}
            for i, label in enumerate(labels)]


ACTS = pd.DataFrame(
    [row for doc in STAB_DOCS for row in act_rows(doc, ["STABBING", "FLEEING"])]
    + [row for doc in RAPE_DOCS for row in act_rows(doc, ["UNDRESSING", "SEXUAL_ASSAULT"])]
    + act_rows("1", ["ARREST"], category="law enforcement")
    + act_rows("13", ["STABBING"])
    + act_rows("2", ["SAID"], category="not an act")
)
CASES = pd.DataFrame({
    "doc_id": STAB_DOCS + RAPE_DOCS + ["13", "14"],
    "final_offenses": ["MURDER"] * 6 + ["RAPE"] * 6 + ["", "THEFT"],
    "acquitted": [False] * 12 + [True, False],
    "year": [2020] * 14,
})


def train():
    return train_models(ACTS, CASES, min_cases=1)


def test_training_data_keeps_convicted_decisions_with_acts():
    docs, sequences, labels = training_data(ACTS, CASES, excluded={"not an act"}, level="offense", min_cases=1)

    assert sorted(docs, key=int) == STAB_DOCS + RAPE_DOCS
    assert len(sequences) == len(labels) == 12


def test_training_data_uses_the_offense_group_at_group_level():
    _, _, labels = training_data(ACTS, CASES, excluded={"not an act"}, level="group", min_cases=1)

    assert set(labels) == {"killing", "sexual"}


def test_training_data_leaves_out_excluded_categories():
    docs, sequences, _ = training_data(ACTS, CASES, excluded={"not an act"}, level="offense", min_cases=1)
    acts_of = dict(zip(docs, sequences))

    assert any("ARREST" in itemset for itemset in acts_of["1"])
    assert not any("SAID" in itemset for itemset in acts_of["2"])


def test_every_level_gets_all_three_models():
    bundle = train()

    assert set(bundle["levels"]) == set(LEVELS)
    for models in bundle["levels"].values():
        assert set(models) == {"majority", "logistic", "sequential rules"}


def test_the_trained_models_predict_the_offense_of_a_new_sequence():
    models = train()["levels"]["offense"]
    stabbing = [frozenset({"STABBING"}), frozenset({"FLEEING"})]

    assert models["logistic"].predict([stabbing]) == ["MURDER"]
    assert models["sequential rules"].predict([stabbing]) == ["MURDER"]


def test_the_bundle_records_how_the_models_were_made():
    bundle = train()

    assert bundle["decisions"] == {"group": 12, "offense": 12}
    assert bundle["classes"]["offense"] == ["MURDER", "RAPE"]
    assert bundle["excluded"] == {"not an act"}
    assert "min_support" in bundle["rule_settings"]
    assert bundle["versions"]["scikit-learn"]


def test_saved_models_load_into_the_prototype_analyzer(tmp_path):
    model_path = tmp_path / "models" / "offense_models.joblib"
    save_models(train(), model_path=model_path, results=tmp_path / "results")
    saved = joblib.load(model_path)

    analyzer = DecisionAnalyzer(saved["levels"], saved["excluded"], matchers=(None, None, {}))
    assert analyzer.levels["offense"]["logistic"].predict([[frozenset({"UNDRESSING"})]]) == ["RAPE"]


def test_saving_writes_the_rules_of_each_level(tmp_path):
    save_models(train(), model_path=tmp_path / "m.joblib", results=tmp_path)

    for level in LEVELS:
        rules = pd.read_csv(tmp_path / f"offense_rules_{level}.csv")
        assert len(rules) > 0


def test_training_without_any_convicted_decision_fails_clearly():
    with pytest.raises(ValueError, match="no convicted decision"):
        train_models(ACTS, CASES.assign(acquitted=True), min_cases=1)
