import pandas as pd
import pytest

from collect_decisions import Paragraph
from extract_offenses import LEXICON_PATH, OffenseMatcher
from prepare_text import convictions, narrative_paragraphs, split_sentences


def p(text, quoted=False):
    return Paragraph(text, quoted)


WITH_PROSECUTION_VERSION = [
    p("The Antecedents"),
    p("Accused was charged with Murder in an Information that reads:"),
    p("That on or about June 1, 2015, the accused did then and there stab the victim. CONTRARY TO LAW.", True),
    p("Version of the Prosecution"),
    p("On June 1, 2015, the accused and the victim had a drinking session."),
    p("An argument ensued and the accused stabbed the victim."),
    p("Identification of the accused"),
    p("A witness saw the accused run away."),
    p("Version of the Defense"),
    p("The accused claimed he was asleep at home."),
    p("The Ruling of the RTC"),
    p("WHEREFORE, the accused is found GUILTY of Homicide. SO ORDERED.", True),
    p("Issue"),
    p("Our Ruling"),
    p("WHEREFORE, the appeal is DENIED. Accused-appellant is found GUILTY beyond reasonable doubt of Murder and is sentenced to reclusion perpetua."),
    p("SO ORDERED."),
]

WITHOUT_PROSECUTION_VERSION = [
    p("The Facts"),
    p("AAA was walking home when the accused grabbed her bag."),
    p("The Testimony", ),
    p("Q: What happened next? A: He ran.", True),
    p("The RTC Ruling"),
    p("The RTC convicted the accused."),
    p("The Court's Ruling"),
    p("ACCORDINGLY, the Petition is DENIED."),
]

WITHOUT_HEADINGS = [
    p("Accused was charged with qualified theft."),
    p("She worked as a cashier and took money from the register."),
    p("In its Decision, the RTC found her guilty as charged:"),
    p("WHEREFORE, the accused is found GUILTY beyond reasonable doubt of Qualified Theft. SO ORDERED.", True),
    p("Hence, the present Petition."),
    p("ACCORDINGLY, the Petition is DENIED. The Decision of the Court of Appeals is AFFIRMED."),
]


def texts(paragraphs):
    return [paragraph.text for paragraph in paragraphs]


def test_without_headings_the_narrative_ends_where_the_court_starts_its_analysis():
    paragraphs = [
        p("On May 1, 2010, the accused stabbed the victim."),
        p("He then fled."),
        p("The appeal lacks merit."),
        p("In People v. Cruz, this Court held that a rape victim's delay in reporting is not fatal."),
    ]

    assert texts(narrative_paragraphs(paragraphs)) == ["On May 1, 2010, the accused stabbed the victim.", "He then fled."]


def test_the_prosecution_version_is_used_when_the_decision_has_one():
    assert texts(narrative_paragraphs(WITH_PROSECUTION_VERSION)) == [
        "On June 1, 2015, the accused and the victim had a drinking session.",
        "An argument ensued and the accused stabbed the victim.",
        "Identification of the accused",
        "A witness saw the accused run away.",
    ]


def test_the_facts_section_is_used_up_to_the_lower_court_ruling_otherwise():
    assert texts(narrative_paragraphs(WITHOUT_PROSECUTION_VERSION)) == [
        "AAA was walking home when the accused grabbed her bag.",
        "The Testimony",
    ]


def test_quoted_testimony_questions_are_left_out_of_the_narrative():
    narrative = texts(narrative_paragraphs(WITHOUT_PROSECUTION_VERSION))

    assert not any(text.startswith("Q:") for text in narrative)


QUOTED_FACTS = [
    p("The Facts"),
    p("The Information against the accused reads:"),
    p("That on or about May 3, 2016, the accused did then and there kill the victim. CONTRARY TO LAW.", True),
    p("The CA summarized the facts as follows:"),
    p("On May 3, 2016, the accused shot the victim and fled on a motorcycle.", True),
    p("Section 5. Sale of dangerous drugs. The penalty of life imprisonment shall be imposed.", True),
    p("WHEREFORE, the accused is found GUILTY. SO ORDERED.", True),
    p("Issue"),
]


def test_a_quoted_summary_of_the_facts_is_kept():
    assert "On May 3, 2016, the accused shot the victim and fled on a motorcycle." in texts(
        narrative_paragraphs(QUOTED_FACTS)
    )


def test_quoted_informations_laws_and_rulings_are_left_out():
    narrative = texts(narrative_paragraphs(QUOTED_FACTS))

    assert not any("CONTRARY TO LAW" in text or text.startswith(("Section 5", "WHEREFORE")) for text in narrative)


def test_without_headings_the_narrative_ends_where_the_lower_court_ruling_is_quoted():
    assert texts(narrative_paragraphs(WITHOUT_HEADINGS)) == [
        "Accused was charged with qualified theft.",
        "She worked as a cashier and took money from the register.",
        "In its Decision, the RTC found her guilty as charged:",
    ]


