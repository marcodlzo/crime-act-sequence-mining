"""Analyze one decision for the prototype: its act sequence, the predicted offense, and the actual verdict.

The steps are the same as in the analysis: keep the narrated facts, split
them into sentences, find the acts, and drop an act repeated from the
previous sentence with acts. The prediction uses the act set the models were
trained on (all acts, police procedure included); each act keeps its
category, so the page can show police procedure apart from what the accused
did. The offense group and the exact offense are each predicted by the
logistic regression (with probabilities) and by the sequential rules (with
the rule that fired), as trained by train_models.py.

The verdict is read more carefully here than in the dataset (see court_verdict).
"""
import re

from build_dataset import load_matchers
from collect_decisions import Paragraph
from predict_offense import CLASS_PREFIX, act_features, offense_group
from prepare_text import charged_offenses, convictions, guilty_offenses, narrative_paragraphs, split_sentences

TOP_CLASSES = 3
# Below this, the top prediction is shown as unsure. On the 40 convictions of 2026
# with a prediction, the kind of crime was right in nearly every case at 50% or more
# and in fewer than half of the cases below it.
SURE_FROM = 0.5

RULING_START = re.compile(r"^[\"“]?(wherefore|accordingly|for (these|the foregoing) reasons|in view (thereof|of the foregoing|whereof))\b", re.I)
RULING_OUTCOME = re.compile(r"\b(granted|denied|dismissed|affirmed|reversed|acquit\w*|guilty)\b", re.I)
SO_ORDERED = re.compile(r"^[\"“]?so ordered", re.I)
ACQUITS = re.compile(r"\b(acquitted|acquits|acquitting|acquit)\b", re.I)
REVERSES = re.compile(r"\b(reversed|reverses|set aside|sets aside)\b", re.I)
# The Court itself convicts someone, such as a co-accused of the one it acquits.
CONVICTS = re.compile(r"\b(is|are) (hereby )?(found )?guilty\b", re.I)
# "which affirmed the judgment" describes the lower court's ruling, not the Supreme Court's.
LOWER_COURT_AFFIRMED = re.compile(r"\b(which|that|as),?\s+(in turn,?\s+)?affirmed\b", re.I)


def paragraphs_from_text(text):
    """Pasted text as paragraphs: a blank line starts a new paragraph."""
    blocks = [" ".join(line.strip() for line in block.splitlines()) for block in text.replace("\r", "").split("\n\n")]
    return [Paragraph(block.strip(), False) for block in blocks if block.strip()]


def final_ruling(paragraphs):
    """The Court's own ruling, from its last WHEREFORE (or similar) that states an outcome to SO ORDERED."""
    start = None
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.quoted and RULING_START.match(paragraph.text) and RULING_OUTCOME.search(paragraph.text):
            start = index
    if start is None:
        return ""
    ruling = []
    for paragraph in paragraphs[start:]:
        ruling.append(paragraph.text)
        if SO_ORDERED.match(paragraph.text):
            break
    return " ".join(ruling)


def court_verdict(paragraphs, matcher):
    """prepare_text.convictions, with three kinds of rulings it misses.

    convictions() reads an acquittal as a conviction when the ruling mentions
    that a lower court had "affirmed" one, and it misses "ACQUITTING" and rulings
    that open with "FOR THESE REASONS". The published results were made with
    it, so it is left as it is and the prototype corrects the reading here.
    """
    verdict = convictions(paragraphs, matcher)
    ruling = final_ruling(paragraphs)
    affirms = re.search(r"\baffirmed\b", LOWER_COURT_AFFIRMED.sub("", ruling), re.I)
    if ACQUITS.search(ruling) and REVERSES.search(ruling) and not affirms and not CONVICTS.search(ruling):
        return {**verdict, "final_offenses": [], "acquitted": True}
    if not verdict["acquitted"]:
        found = guilty_offenses(ruling, matcher, charged_offenses(paragraphs, matcher))
        if found:
            verdict = {**verdict, "final_offenses": found}
    return verdict


def rule_evidence(sequence, antecedent):
    """The steps a matching rule rests on: for each part of the rule, the first later step with all its acts."""
    evidence, start = [], 0
    for acts in antecedent:
        step = next(i for i in range(start, len(sequence)) if set(acts) <= sequence[i])
        evidence.append({"step": step, "acts": sorted(acts)})
        start = step + 1
    return evidence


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
            "sure": bool(ranked[0][1] >= SURE_FROM),
            "rule": None if rule is None else {
                "offense": rule.consequent[0][0][len(CLASS_PREFIX):],
                "evidence": rule_evidence(sequence, rule.antecedent),
                "confidence": float(rule.confidence),
                "support": float(rule.support),
                "lift": float(rule.lift),
            },
        }

    def analyze(self, paragraphs):
        steps, sentence_count = self.act_steps(paragraphs)
        sequence = [frozenset(act["label"] for act in step["acts"]) for step in steps]
        verdict = court_verdict(paragraphs, self.offense_matcher)
        verdict["final_group"] = offense_group(verdict["final_offenses"][0]) if verdict["final_offenses"] else None
        return {
            "narrative_sentences": sentence_count,
            "sequence": steps,
            "prediction": {level: self._predict(models, sequence) for level, models in self.levels.items()}
            if sequence else None,
            "verdict": verdict,
        }
