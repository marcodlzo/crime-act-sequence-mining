"""Find the offenses named in each sentence, using the lexicon.

Each sentence is split into words, and every run of 1 to N words is looked
up in the lexicon, where N is the length of the longest alias (8 words, as
in "robbery with violence against or intimidation of persons"). A fixed
window of 1 to 4 words would miss the longer names.

The longest alias wins: in "robbery with homicide" only the special complex
crime ROBBERY_WITH_HOMICIDE is found, not ROBBERY and HOMICIDE as well. Matches
do not overlap, and the search moves left to right, so offenses come out in
the order the sentence names them.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEXICON_PATH = ROOT / "data" / "lexicon" / "lexicon.csv"

# A word is letters and digits, optionally with an apostrophe inside it, as
# in "d'etat".
WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def tokenize(text):
    """Lowercase words. Hyphens split words, so "large-scale" matches "large scale"."""
    text = text.lower().replace("’", "'").replace("‘", "'").replace("-", " ")
    return WORD.findall(text)


class OffenseMatcher:
    """Finds lexicon aliases in text, longest match first."""

    def __init__(self, lexicon):
        self.phrases = {}
        for alias, label in zip(lexicon["alias"], lexicon["label"]):
            self.phrases[tuple(tokenize(alias))] = (alias, label)
        self.max_words = max(len(words) for words in self.phrases)

    def find(self, text):
        """Every offense named in the text, with the word positions it covers."""
        words = tokenize(text)
        matches, i = [], 0
        while i < len(words):
            for n in range(min(self.max_words, len(words) - i), 0, -1):
                found = self.phrases.get(tuple(words[i : i + n]))
                if found:
                    alias, label = found
                    matches.append({"start": i, "end": i + n, "alias": alias, "label": label})
                    i += n
                    break
            else:
                i += 1
        return matches

    def labels(self, text):
        """The offense labels in the text, in order, each listed once."""
        return list(dict.fromkeys(match["label"] for match in self.find(text)))


def find_offenses_in_sentences(sentences, matcher):
    """One row per offense found: doc_id, sentence_index, label, alias.

    `sentences` has the columns doc_id, sentence_index, and text. An offense
    named twice in one sentence gives one row.
    """
    rows = []
    for doc_id, sentence_index, text in sentences[["doc_id", "sentence_index", "text"]].itertuples(index=False):
        seen = set()
        for match in matcher.find(text):
            if match["label"] in seen:
                continue
            seen.add(match["label"])
            rows.append(
                {"doc_id": doc_id, "sentence_index": sentence_index, "label": match["label"], "alias": match["alias"]}
            )
    return pd.DataFrame(rows, columns=["doc_id", "sentence_index", "label", "alias"])
