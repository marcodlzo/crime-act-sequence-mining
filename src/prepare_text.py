"""Keep the narrated facts of a decision, split them into sentences, and read the verdict.

Steps 2.2 of the method:
  narrative_paragraphs  the account of what happened. If the decision has a
                        "Version of the Prosecution", only that part is kept;
                        otherwise the facts section is kept up to the defense's
                        version or the lower courts' rulings. A quoted summary
                        of the facts (often the Court of Appeals' words) is
                        kept, but quoted Informations, testimony questions and
                        answers, laws, and rulings are dropped, because they
                        name offenses as charges or law, not as events.
  split_sentences       sentences, without breaking at "No.", "Sec.", "R.A.",
                        "Atty.", initials, and similar abbreviations.
  convictions           the offenses the accused was finally found guilty of,
                        read from the Supreme Court's own dispositive portion
                        ("WHEREFORE ... GUILTY beyond reasonable doubt of ...").
                        When the Court only affirms, the lower court's finding
                        is used. These are the labels the act sequences are
                        later used to predict.
"""
import re

HEADING_MAX_WORDS = 12
DISPOSITIVE_START = re.compile(r"^(wherefore|accordingly|in view (thereof|of the foregoing|whereof))\b", re.I)
SO_ORDERED = re.compile(r"^so ordered", re.I)

PROSECUTION_HEADING = re.compile(
    r"version of the prosecution|prosecution'?s version|evidence (for|of) the prosecution", re.I
)
FACTS_HEADING = re.compile(r"antecedent|\bfacts\b|^(the )?case$", re.I)
# Headings that end the narrative: the defense's story, the lower courts'
# rulings, the issues, and the Supreme Court's own discussion.
END_HEADING = re.compile(
    r"version of the defen[cs]e|defen[cs]e'?s version|evidence (for|of) the defen[cs]e"
    r"|(ruling|decision|judgment)s? of the (rtc|regional trial court|trial court|ca|court of appeals"
    r"|appellate court|sandiganbayan)"
    r"|^(the )?(rtc|ca|trial court|court of appeals|sandiganbayan)('s)? (ruling|decision|judgment)"
    r"|\bissues?\b|the present (appeal|petition)|^(our|the court'?s|this court'?s) ruling|^ruling\b"
    r"|arguments of the parties",
    re.I,
)

# How the Supreme Court usually opens its own analysis, used to end the
# narrative in decisions that have no headings.
ANALYSIS_START = re.compile(
    r"^(the (appeal|petition)|this (appeal|petition)) (is|lacks|has|must|should|deserves)\b"
    r"|^(we|this court|the court) (find|affirm|agree|deny|grant|sustain|rule|resolve|dismiss|reverse|modify)\b"
    r"|^(the )?(appeal|petition) is (meritorious|bereft|without merit|unmeritorious|impressed)",
    re.I,
)

# Quoted paragraphs inside the facts that are not part of the story: the
# Informations (charge sheets), testimony in question-and-answer form, quoted
# laws, and quoted rulings.
NOT_NARRATIVE = re.compile(
    r"contrary to law"
    r"|^\s*[\"“]?(that\s+(on|sometime|in|during|from|at)\b)"
    r"|^\s*[\"“]?(q|a|pros|atty|court|fiscal|witness)\s*[.:]"
    r"|^\s*[\"“]?(sec(tion)?\.?|art(icle)?\.?)\s*\d"
    r"|^\s*[\"“]?(wherefore|accordingly|so ordered)",
    re.I,
)

# Offenses that decisions name by statute and section rather than by name:
# (law number, section) -> label. The law number is matched loosely, so
# "R.A. No. 9165", "RA 9165" and "Republic Act No. 9165" all work.
STATUTE_SECTIONS = {
    ("9165", "5"): "ILLEGAL_SALE_OF_DRUGS",
    ("9165", "11"): "ILLEGAL_POSSESSION_OF_DRUGS",
    ("9165", "12"): "ILLEGAL_POSSESSION_OF_DRUG_PARAPHERNALIA",
    ("7610", "5"): "LASCIVIOUS_CONDUCT",
    ("7610", "10"): "CHILD_ABUSE",
    ("9262", "5"): "VIOLENCE_AGAINST_WOMEN",
    ("10591", "28"): "ILLEGAL_POSSESSION_OF_FIREARMS",
    ("3019", "3"): "GRAFT",
}
STATUTE_CITATION = re.compile(
    r"sec(?:tion|\.)?\s*(\d+)[^.;]{0,60}?(?:r\.?\s*a\.?|republic\s+act)\s*(?:no\.?\s*)?(\d{4,5})", re.I
)
BOUNCING_CHECKS = re.compile(r"\b(b\.?\s*p\.?|batas pambansa)\s*(blg\.?\s*)?22\b", re.I)
ACQUITTAL = re.compile(r"\bacquitted\b|\bacquits\b|\bacquit\s+(the\s+)?accused", re.I)
# Ways a ruling refers back to the charge instead of naming the offense.
AS_CHARGED = re.compile(r"\b(as charged|(crimes?|offenses?) charged)\b", re.I)
CHARGE_SENTENCE = re.compile(
    r"\bcharged\s+(\w+\s+){0,3}?with\b|\binformations?\s+(for|charging)\b|\bindicted for\b", re.I
)

# Words that end the part of a dispositive sentence that names the offense.
OFFENSE_PHRASE_END = re.compile(r"\bsentenc|\bimpos|\bto suffer|\bpenalty|;|\bso ordered", re.I)

# Abbreviations whose final period does not end a sentence.
ABBREVIATIONS = re.compile(
    r"\b(No|Nos|Art|Arts|Sec|Secs|Par|Pars|vs|v|Inc|Corp|Co|Jr|Sr|Mr|Mrs|Ms|Dr|Atty|Hon|Engr|Brgy|St|Gen|Col"
    r"|Lt|Sgt|Capt|Insp|Supt|Blg|Php|Rep|Prov|al|cf|Exh|Exhs|Id|JJ|SAJ|CJ)\."
)
# Legal citations such as "R.A." and "G.R.": none of their periods ends a sentence.
LEGAL_ACRONYMS = re.compile(r"\b(R\.A|P\.D|B\.P|G\.R|A\.M|S\.C|C\.A|E\.O)\.")
DOTTED_ACRONYM = re.compile(r"\b(?:[A-Za-z]\.){2,}")
INITIAL = re.compile(r"\b([A-Z])\.(?=\s)")
SENTENCE_END = re.compile(r"([.!?][\"”’)\]]*)\s+(?=[\"“(\[]?[A-Z])")
HIDDEN_PERIOD = ""


def is_heading(paragraph):
    text = paragraph.text.strip()
    return (
        not paragraph.quoted
        and 0 < len(text.split()) <= HEADING_MAX_WORDS
        and not text.endswith((".", ":", ";", ","))
    )


def _first_index(paragraphs, start, test):
    return next((i for i in range(start, len(paragraphs)) if test(paragraphs[i])), None)


def _narrative_end(paragraphs, start):
    """Where the narrative stops.

    An ending heading if there is one. Otherwise the first sign that the
    lower courts' rulings or the Supreme Court's own analysis has begun: a
    quoted dispositive portion, or an opening such as "The appeal lacks merit".
    """
    by_heading = _first_index(paragraphs, start, lambda p: is_heading(p) and END_HEADING.search(p.text))
    if by_heading is not None:
        return by_heading
    ends = [
        _first_index(paragraphs, start, lambda p: p.quoted and DISPOSITIVE_START.match(p.text)),
        _first_index(paragraphs, start, lambda p: not p.quoted and ANALYSIS_START.match(p.text)),
    ]
    ends = [end for end in ends if end is not None]
    return min(ends) if ends else len(paragraphs)


def narrative_range(paragraphs):
    """(start, end) indexes of the part of the decision that tells what happened."""
    prosecution = _first_index(paragraphs, 0, lambda p: is_heading(p) and PROSECUTION_HEADING.search(p.text))
    if prosecution is not None:
        start = prosecution + 1
    else:
        facts = _first_index(paragraphs, 0, lambda p: is_heading(p) and FACTS_HEADING.search(p.text))
        start = facts + 1 if facts is not None else 0
    return start, _narrative_end(paragraphs, start)


def narrative_paragraphs(paragraphs):
    """The paragraphs in which the court tells what happened, without charges, testimony Q&A, laws or rulings."""
    start, end = narrative_range(paragraphs)
    return [
        paragraph
        for paragraph in paragraphs[start:end]
        if not (paragraph.quoted and NOT_NARRATIVE.search(paragraph.text))
    ]


def charged_offenses(paragraphs, matcher):
    """Offenses the accused was charged with.

    Read from the paragraphs before the narrative starts, the case captions
    such as "(For Violation of Section 11 of Republic Act No. 9165)", and the
    quoted Informations, wherever they are.
    """
    start, end = narrative_range(paragraphs)
    charge_texts = [paragraph.text for paragraph in paragraphs[:start]]
    charge_texts += [
        paragraph.text
        for paragraph in paragraphs[start:]
        if re.match(r"\(?\s*for\s+(violation|the crime)", paragraph.text, re.I)
        or re.search(r"contrary to law", paragraph.text, re.I)
    ]
    # Older decisions often have no captions and say it in the narrative:
    # "Appellant was charged with violation of Section 5 ...".
    charge_texts += [
        sentence
        for paragraph in paragraphs[start:end]
        for sentence in split_sentences(paragraph.text)
        if CHARGE_SENTENCE.search(sentence)
    ]
    text = " ".join(charge_texts)
    return list(dict.fromkeys(matcher.labels(text) + statute_offenses(text)))


def split_sentences(text):
    """Split text into sentences, keeping abbreviations and citations whole."""
    protected = LEGAL_ACRONYMS.sub(lambda m: m.group(0).replace(".", HIDDEN_PERIOD), text)
    # Inside "p.m." or "i.e." only the inner periods are protected, because
    # "9 p.m. They" can end a sentence.
    protected = DOTTED_ACRONYM.sub(lambda m: m.group(0)[:-1].replace(".", HIDDEN_PERIOD) + ".", protected)
    protected = ABBREVIATIONS.sub(lambda m: m.group(0)[:-1] + HIDDEN_PERIOD, protected)
    protected = INITIAL.sub(lambda m: m.group(1) + HIDDEN_PERIOD, protected)

    sentences, start = [], 0
    for match in SENTENCE_END.finditer(protected):
        sentences.append(protected[start : match.end(1)])
        start = match.end()
    sentences.append(protected[start:])
    return [s.replace(HIDDEN_PERIOD, ".").strip() for s in sentences if s.strip()]


def statute_offenses(text):
    """Offenses cited by statute and section, such as "Section 5 of R.A. No. 9165"."""
    labels = []
    for section, law in STATUTE_CITATION.findall(text):
        label = STATUTE_SECTIONS.get((law, section))
        if label:
            labels.append(label)
    if BOUNCING_CHECKS.search(text):
        labels.append("BOUNCING_CHECKS")
    return labels


def guilty_offenses(text, matcher, charged=()):
    """Offenses named right after each "guilty" in the text, in order, each once.

    "Guilty as charged" names no offense, so the `charged` offenses are used.
    """
    labels = []
    for match in re.finditer(r"\bguilty\b", text, re.I):
        if re.search(r"\bnot\s*$", text[: match.start()], re.I):
            continue
        phrase = split_sentences(text[match.end() : match.end() + 400])[0]
        end = OFFENSE_PHRASE_END.search(phrase)
        phrase = phrase[: end.start()] if end else phrase
        found = matcher.labels(phrase) + statute_offenses(phrase)
        if not found and AS_CHARGED.search(phrase):
            found = list(charged)
        if not found:
            # Some rulings name the law only after the sentence: "GUILTY ...,
            # and hereby sentences him ... for Violation of Section 5, R.A. 9165".
            # A statute citation is specific enough to trust there.
            found = statute_offenses(split_sentences(text[match.end() : match.end() + 600])[0])
        labels += found
    return list(dict.fromkeys(labels))


def _dispositive_blocks(paragraphs):
    """Each dispositive portion as (quoted, text), from WHEREFORE to SO ORDERED."""
    blocks, current = [], None
    for paragraph in paragraphs:
        if DISPOSITIVE_START.match(paragraph.text.strip()):
            current = [paragraph.quoted, [paragraph.text]]
            blocks.append(current)
        elif current is not None:
            current[1].append(paragraph.text)
            if SO_ORDERED.match(paragraph.text.strip()):
                current = None
    return [(quoted, " ".join(texts)) for quoted, texts in blocks]


def convictions(paragraphs, matcher):
    """What the accused was found guilty of.

    Returns a dict with:
      final_offenses        labels from the Supreme Court's own dispositive portion,
                            or the lower court's when the Court only affirms
      lower_court_offenses  labels from the latest quoted lower-court ruling that
                            finds the accused guilty
      acquitted             True when the Court's dispositive portion acquits
    """
    charged = charged_offenses(paragraphs, matcher)
    blocks = _dispositive_blocks(paragraphs)
    own = [text for quoted, text in blocks if not quoted]
    quoted_findings = [guilty_offenses(text, matcher, charged) for quoted, text in blocks if quoted]
    quoted_findings = [labels for labels in quoted_findings if labels]

    lower_court = quoted_findings[-1] if quoted_findings else []
    final_text = own[-1] if own else ""
    # Only the verb counts: "The acquittal of X is deemed VACATED" reinstates a conviction.
    acquitted = bool(ACQUITTAL.search(final_text))
    final = guilty_offenses(final_text, matcher, charged)
    # An acquittal on one count while the rest of the ruling is affirmed
    # leaves the accused convicted of the affirmed offenses.
    if acquitted and re.search(r"\baffirmed\b", final_text, re.I):
        acquitted = False
    if not final and not acquitted:
        final = lower_court
    return {"final_offenses": final, "lower_court_offenses": lower_court, "acquitted": acquitted}
