"""Build the lexicon of criminal acts narrated in the facts of a decision.

Run from the project root:
    .venv/Scripts/python src/build_act_lexicon.py

Writes data/lexicon/acts.csv with the same columns as the offense lexicon
(alias, label, category, source, ngram_len), so the same OffenseMatcher reads it.

Why acts as well as offenses: courts name offenses in writing order (the
charge first, then the legal discussion), but they narrate what happened in
time order: "they had a drinking session ... an argument ensued ... the
accused stabbed the victim ... and fled". Sequences of acts therefore follow
the order of events.

The aliases were chosen by reading the narrative sentences of about 130
decisions. Precision matters more than recall: a wrong act in a sequence
misleads the pattern mining, while a missed one only shortens it. So common
verbs that also have everyday or legal meanings are only listed with the
words around them ("took her bag", not "took", which also appears in "took
place" and "took the witness stand"; "an argument ensued", not "argued",
which usually means a legal argument).

The offense lexicon is matched separately, so an alias here may also be an
offense alias ("raped").
"""
from pathlib import Path

import pandas as pd

from extract_offenses import tokenize

ROOT = Path(__file__).resolve().parents[1]
ACTS_PATH = ROOT / "data" / "lexicon" / "acts.csv"
SOURCE = "hand-curated from SC decisions"
IGNORED_CATEGORY = "not an act"
COLUMNS = ["alias", "label", "category", "source", "ngram_len"]

PRONOUNS = ["him", "her", "them", "the victim"]
POSSESSIVES = ["his", "her", "their", "the"]


def combine(verbs, middles, objects=("",)):
    """Every "verb middle object" phrase, such as "took her bag"."""
    return [" ".join(part for part in (verb, middle, obj) if part) for verb in verbs for middle in middles for obj in objects]


PROPERTY_OBJECTS = [
    "bag", "wallet", "cellphone", "cell phone", "mobile phone", "money", "cash", "necklace", "jewelry",
    "bracelet", "ring", "watch", "purse", "motorcycle", "belongings", "valuables", "earrings",
]
DWELLINGS = ["house", "room", "home", "store", "residence", "compound", "yard"]

