"""Analyze one decision for the prototype: its act sequence, the predicted offense, and the actual verdict.

The steps are the same as in the analysis: keep the narrated facts, split
them into sentences, find the acts, and drop an act repeated from the
previous sentence with acts. The prediction uses the act set the models were
trained on (all acts, police procedure included); each act keeps its
category, so the page can show police procedure apart from what the accused
did. The offense group and the exact offense are each predicted by the
logistic regression (with probabilities) and by the sequential rules (with
the rule that fired), as trained by train_models.py.
"""
from build_dataset import load_matchers
from collect_decisions import Paragraph
from predict_offense import CLASS_PREFIX, act_features, offense_group
from prepare_text import convictions, narrative_paragraphs, split_sentences

TOP_CLASSES = 3


def paragraphs_from_text(text):
    """Pasted text as paragraphs: a blank line starts a new paragraph."""
    blocks = [" ".join(line.strip() for line in block.splitlines()) for block in text.replace("\r", "").split("\n\n")]
    return [Paragraph(block.strip(), False) for block in blocks if block.strip()]


class DecisionAnalyzer:
    def __init__(self, levels, excluded, matchers=None):
        """`levels` maps "group" and "offense" to {"logistic": model, "sequential rules": model}."""
        self.levels = levels
        self.excluded = set(excluded)
        self.offense_matcher, self.act_matcher, self.act_categories = matchers or load_matchers()

    def act_steps(self, paragraphs):
        """Each sentence that adds an act, with the new acts, their categories,
        and the characters of the sentence that matched each one first."""
        sentences = [s for paragraph in narrative_paragraphs(paragraphs) for s in split_sentences(paragraph.text)]
        steps, previous = [], set()
        for index, sentence in enumerate(sentences):
            spans = {}
            for match in self.act_matcher.find(sentence):
                if self.act_categories.get(match["label"]) not in self.excluded:
                    spans.setdefault(match["label"], [match["char_start"], match["char_end"]])
            acts = list(spans)
            new = [act for act in acts if act not in previous]
            if acts:
                previous = set(acts)
            if new:
                steps.append({"sentence_index": index, "sentence": sentence,
                              "acts": [{"label": act, "category": self.act_categories[act], "span": spans[act]}
                                       for act in new]})
        return steps, len(sentences)

    @staticmethod
    def _predict(models, sequence):
        logistic = models["logistic"].pipeline
        probabilities = logistic.predict_proba([act_features(sequence)])[0]
        ranked = sorted(zip(logistic.classes_, probabilities), key=lambda pair: -pair[1])[:TOP_CLASSES]
        rule = models["sequential rules"].explain(sequence)
        return {
            "probabilities": [{"offense": label, "probability": float(p)} for label, p in ranked],
            "rule": None if rule is None else {
                "offense": rule.consequent[0][0][len(CLASS_PREFIX):],
                "acts": [act for itemset in rule.antecedent for act in sorted(itemset)],
                "confidence": float(rule.confidence),
                "support": float(rule.support),
                "lift": float(rule.lift),
            },
        }

    def analyze(self, paragraphs):
        steps, sentence_count = self.act_steps(paragraphs)
        sequence = [frozenset(act["label"] for act in step["acts"]) for step in steps]
        verdict = convictions(paragraphs, self.offense_matcher)
        verdict["final_group"] = offense_group(verdict["final_offenses"][0]) if verdict["final_offenses"] else None
        return {
            "narrative_sentences": sentence_count,
            "sequence": steps,
            "prediction": {level: self._predict(models, sequence) for level, models in self.levels.items()}
            if sequence else None,
            "verdict": verdict,
        }
