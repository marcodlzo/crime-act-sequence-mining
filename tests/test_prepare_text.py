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


@pytest.mark.parametrize(
    "text, sentences",
    [
        ("He ran. She stayed.", ["He ran.", "She stayed."]),
        ("He violated Sec. 5 of R.A. No. 9165. He was arrested.", ["He violated Sec. 5 of R.A. No. 9165.", "He was arrested."]),
        ("PO1 Cruz and Atty. Reyes met at 9 p.m. They talked.", ["PO1 Cruz and Atty. Reyes met at 9 p.m.", "They talked."]),
        ("Justice M. Lopez concurred. Done.", ["Justice M. Lopez concurred.", "Done."]),
        ("See People v. Santos. It applies.", ["See People v. Santos.", "It applies."]),
        ("He asked, \"Why?\" Then he left.", ["He asked, \"Why?\"", "Then he left."]),
    ],
)
def test_split_sentences(text, sentences):
    assert split_sentences(text) == sentences


@pytest.fixture(scope="module")
def matcher():
    return OffenseMatcher(pd.read_csv(LEXICON_PATH))


def test_the_supreme_courts_own_finding_of_guilt_is_the_final_offense(matcher):
    result = convictions(WITH_PROSECUTION_VERSION, matcher)

    assert result["final_offenses"] == ["MURDER"]
    assert result["lower_court_offenses"] == ["HOMICIDE"]
    assert not result["acquitted"]


def test_when_the_supreme_court_only_affirms_the_lower_court_offense_is_final(matcher):
    result = convictions(WITHOUT_HEADINGS, matcher)

    assert result["final_offenses"] == ["QUALIFIED_THEFT"]


def test_an_acquittal_is_recorded(matcher):
    paragraphs = [
        p("WHEREFORE, the accused is found GUILTY beyond reasonable doubt of Rape. SO ORDERED.", True),
        p("WHEREFORE, the appeal is GRANTED. Accused-appellant is ACQUITTED of the crime of Rape for failure of the prosecution to prove his guilt beyond reasonable doubt."),
    ]

    result = convictions(paragraphs, matcher)

    assert result["acquitted"]
    assert result["final_offenses"] == []
    assert result["lower_court_offenses"] == ["RAPE"]


def test_vacating_an_acquittal_is_not_an_acquittal(matcher):
    paragraphs = [
        p("WHEREFORE, the accused is found GUILTY beyond reasonable doubt of Murder. SO ORDERED.", True),
        p("WHEREFORE, the Decision is AFFIRMED with MODIFICATIONS. The acquittal of accused Marvin is deemed VACATED."),
    ]

    result = convictions(paragraphs, matcher)

    assert not result["acquitted"]
    assert result["final_offenses"] == ["MURDER"]


def test_an_acquittal_on_one_count_keeps_the_affirmed_convictions(matcher):
    paragraphs = [
        p("WHEREFORE, the accused is found GUILTY beyond reasonable doubt of Rape. SO ORDERED.", True),
        p("WHEREFORE, the Decision is AFFIRMED with MODIFICATION: the damages are increased; and "
          "the appellant is ACQUITTED in Criminal Case No. 24762-R. SO ORDERED."),
    ]

    result = convictions(paragraphs, matcher)

    assert not result["acquitted"]
    assert result["final_offenses"] == ["RAPE"]


def test_guilty_as_charged_uses_the_offenses_named_before_the_narrative(matcher):
    paragraphs = [
        p("Criminal Case No. 15711-13"),
        p("(For Violation of Section 5 of Republic Act No. 9165)"),
        p("The Facts"),
        p("The accused sold a sachet to the poseur-buyer."),
        p("Issue"),
        p("WHEREFORE, the accused is found GUILTY as charged. SO ORDERED.", True),
        p("ACCORDINGLY, the appeal is DENIED."),
    ]

    assert convictions(paragraphs, matcher)["final_offenses"] == ["ILLEGAL_SALE_OF_DRUGS"]


def test_charges_in_captions_are_found_when_the_decision_has_no_facts_heading(matcher):
    paragraphs = [
        p("This Court resolves the Appeal from the Decision of the Court of Appeals."),
        p("Criminal Case No. 15711-13"),
        p("(For Violation of Section 11 of Republic Act No. 9165)"),
        p("The accused was caught with a sachet of shabu."),
        p("WHEREFORE, the accused is found GUILTY as charged. SO ORDERED.", True),
        p("ACCORDINGLY, the appeal is DENIED."),
    ]

    assert convictions(paragraphs, matcher)["final_offenses"] == ["ILLEGAL_POSSESSION_OF_DRUGS"]


def test_guilty_of_the_crime_charged_uses_a_charge_named_in_the_narrative(matcher):
    paragraphs = [
        p("Appellant was charged with violation of Section 5, Article II of R.A. No. 9165."),
        p("The poseur-buyer handed the marked money to appellant."),
        p("WHEREFORE, the court finds accused GUILTY beyond reasonable doubt of the crime charged. SO ORDERED.", True),
        p("WHEREFORE, the Decision of the Court of Appeals is AFFIRMED."),
    ]

    assert convictions(paragraphs, matcher)["final_offenses"] == ["ILLEGAL_SALE_OF_DRUGS"]


def test_a_statute_named_after_the_sentence_is_still_found(matcher):
    paragraphs = [
        p("WHEREFORE, the Court finds accused GUILTY beyond reasonable doubt, and hereby sentences him to suffer "
          "life imprisonment in Criminal Case No. 03-317 for Violation of Section 5, R.A. 9165. SO ORDERED.", True),
        p("WHEREFORE, the appeal is DISMISSED."),
    ]

    assert convictions(paragraphs, matcher)["final_offenses"] == ["ILLEGAL_SALE_OF_DRUGS"]


def test_the_offense_after_guilty_is_read_up_to_the_sentence(matcher):
    paragraphs = [
        p("WHEREFORE, accused is GUILTY beyond reasonable doubt of two counts of Statutory Rape, and is sentenced to suffer reclusion perpetua for the death of the victim by homicide."),
    ]

    assert convictions(paragraphs, matcher)["final_offenses"] == ["RAPE"]
