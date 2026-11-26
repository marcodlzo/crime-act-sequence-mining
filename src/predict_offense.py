"""Predict the offense a decision ends in from the acts narrated in its facts.

Research question 3. Three models are compared on the same decisions:
  majority         always predicts the most common offense (the baseline)
  logistic         logistic regression on which acts occur and which act
                   comes before which ("STABBING>FLEEING")
  sequential rules GSP rules of the form <acts> => <offense>: the offense is
                   added to each training sequence as a last itemset ("=MURDER"),
                   patterns are mined, and the rule with the highest confidence
                   whose acts appear in a new decision gives the prediction.
                   This model can show the rule behind each prediction.
"""
from collections import Counter

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from mine_patterns import generate_rules, gsp, sequence_contains

OTHER = "OTHER"
CLASS_PREFIX = "="

# Offenses grouped by the kind of crime. Offenses in one group often share the
# same acts and differ in legal qualification: murder and homicide are both
# killings, and murder needs a qualifying circumstance such as treachery. The
# group is therefore predicted as well as the exact offense.
OFFENSE_GROUPS = {
    "killing": ["MURDER", "HOMICIDE", "PARRICIDE", "INFANTICIDE"],
    "sexual": ["RAPE", "ACTS_OF_LASCIVIOUSNESS", "LASCIVIOUS_CONDUCT", "CHILD_ABUSE", "SEDUCTION", "CHILD_PORNOGRAPHY"],
    "drugs": ["ILLEGAL_SALE_OF_DRUGS", "ILLEGAL_POSSESSION_OF_DRUGS", "ILLEGAL_POSSESSION_OF_DRUG_PARAPHERNALIA"],
    "robbery and theft": [
        "ROBBERY", "ROBBERY_WITH_HOMICIDE", "ROBBERY_WITH_RAPE", "ROBBERY_WITH_PHYSICAL_INJURIES",
        "HIGHWAY_ROBBERY", "CARNAPPING", "THEFT", "QUALIFIED_THEFT",
    ],
    "fraud": ["ESTAFA", "ILLEGAL_RECRUITMENT", "BOUNCING_CHECKS", "OTHER_DECEITS"],
    "trafficking": ["TRAFFICKING_IN_PERSONS"],
    "liberty": ["KIDNAPPING", "SLIGHT_ILLEGAL_DETENTION", "GRAVE_THREATS", "GRAVE_COERCION"],
    "public office": ["GRAFT", "MALVERSATION", "BRIBERY", "TECHNICAL_MALVERSATION", "FALSIFICATION"],
    "violence against women": ["VIOLENCE_AGAINST_WOMEN"],
}
_GROUP_OF = {offense: group for group, offenses in OFFENSE_GROUPS.items() for offense in offenses}


def offense_group(offense):
    return _GROUP_OF.get(offense, "other")


def act_features(sequence):
    """Which acts occur, and for every two acts in different sentences, which came first."""
    features = {}
    for itemset in sequence:
        for act in itemset:
            features[act] = 1
    for position, earlier in enumerate(sequence):
        for later in sequence[position + 1 :]:
            for first in earlier:
                for second in later:
                    if first != second:
                        features[f"{first}>{second}"] = 1
    return features


def prediction_target(cases, min_cases, docs=None, level="offense"):
    """The offense (or offense group) each convicted decision ends in, indexed by doc_id.

    The first offense of the final verdict is used. Acquittals and decisions
    without an offense in the verdict are left out, and so are decisions not
    in `docs` when it is given. Classes with fewer than `min_cases` of the
    remaining decisions are grouped as OTHER.
    """
    convicted = cases[~cases["acquitted"].astype(bool) & (cases["final_offenses"].fillna("") != "")]
    target = pd.Series(convicted["final_offenses"].str.split("|").str[0].values,
                       index=convicted["doc_id"].astype(str), name=level)
    if docs is not None:
        target = target[target.index.isin(set(docs))]
    if level == "group":
        target = target.map(offense_group)
    counts = target.value_counts()
    return target.where(~target.isin(counts[counts < min_cases].index), OTHER)


class RuleClassifier:
    """Predicts an offense with sequential rules <acts> => <offense> mined by GSP."""

    def __init__(self, min_support=0.02, min_confidence=0.3, max_length=4, rank_by="confidence"):
        """`rank_by` is "confidence" or "lift". Ranking by lift favors rules that
        raise an offense's chance the most above how common it is, which keeps
        the most common offense from winning every time."""
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_length = max_length
        self.rank_by = rank_by

    def fit(self, sequences, labels):
        labels = list(labels)
        augmented = [list(sequence) + [frozenset({CLASS_PREFIX + label})] for sequence, label in zip(sequences, labels)]
        patterns = gsp(augmented, self.min_support, self.max_length)
        rules = [rule for rule in generate_rules(patterns, self.min_confidence) if _predicts_an_offense(rule)]
        # Best first by the chosen measure; among equals, the rule with more acts and more support.
        self.rules = sorted(
            rules, key=lambda r: (-getattr(r, self.rank_by), -r.confidence, -_size(r.antecedent), -r.support)
        )
        self.majority = Counter(labels).most_common(1)[0][0]
        return self

    def explain(self, sequence):
        """The rule used for this sequence, or None when the fallback is used."""
        return next((rule for rule in self.rules if sequence_contains(sequence, rule.antecedent)), None)

    def predict(self, sequences):
        predictions = []
        for sequence in sequences:
            rule = self.explain(sequence)
            predictions.append(rule.consequent[0][0][len(CLASS_PREFIX):] if rule else self.majority)
        return predictions


def _predicts_an_offense(rule):
    consequent_items = [item for itemset in rule.consequent for item in itemset]
    antecedent_items = [item for itemset in rule.antecedent for item in itemset]
    return (
        len(consequent_items) == 1
        and consequent_items[0].startswith(CLASS_PREFIX)
        and not any(item.startswith(CLASS_PREFIX) for item in antecedent_items)
    )


def _size(pattern):
    return sum(len(itemset) for itemset in pattern)


def make_models(rule_settings):
    return {
        "majority": lambda: _SklearnSequenceModel(DummyClassifier(strategy="most_frequent")),
        "logistic": lambda: _SklearnSequenceModel(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "sequential rules": lambda: RuleClassifier(**rule_settings),
    }


class _SklearnSequenceModel:
    """A scikit-learn classifier fed with act_features."""

    def __init__(self, estimator):
        self.pipeline = make_pipeline(DictVectorizer(), estimator)

    def fit(self, sequences, labels):
        self.pipeline.fit([act_features(s) for s in sequences], list(labels))
        return self

    def predict(self, sequences):
        return list(self.pipeline.predict([act_features(s) for s in sequences]))


def score(true, predicted):
    return {
        "accuracy": accuracy_score(true, predicted),
        "macro_f1": f1_score(true, predicted, average="macro", zero_division=0),
    }


def cross_validate(sequences, labels, rule_settings, folds=5, seed=42):
    """Accuracy and macro-F1 of every model in each fold of a stratified k-fold split."""
    labels = list(labels)
    rows = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(splitter.split(sequences, labels), start=1):
        for name, make in make_models(rule_settings).items():
            model = make().fit([sequences[i] for i in train], [labels[i] for i in train])
            predicted = model.predict([sequences[i] for i in test])
            rows.append({"model": name, "fold": fold, **score([labels[i] for i in test], predicted)})
    return pd.DataFrame(rows)
