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


