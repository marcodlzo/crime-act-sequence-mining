"""Offline tests for src/collect_decisions.py.

They only read the HTML files saved in data/samples/, so they never touch
the network. Run with:
    .venv\\Scripts\\python.exe -m pytest tests/test_collect_decisions.py -q
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import collect_decisions as cd  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
DECISIONS = sorted(SAMPLES.glob("elibrary_GR-*.html"))
LISTING = SAMPLES / "elibrary_listing_2024-01.html"
RAPE_CASE = SAMPLES / "elibrary_GR-262600_2024-01-31_rape.html"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    # Any accidental download makes the test fail instead of hitting the site.
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not use the network")
    monkeypatch.setattr(cd.requests, "get", refuse)


def test_samples_are_present():
    assert len(DECISIONS) >= 8


# ---------------------------------------------------------------- (a) listing

def test_month_listing_url():
    assert cd.month_listing_url(2024, 1).endswith("/thebookshelf/docmonth/Jan/2024/1")


@pytest.mark.parametrize("title, expected", [
    ("PEOPLE OF THE PHILIPPINES, PLAINTIFF-APPELLEE, VS. AAA, ACCUSED-APPELLANT.", True),
    ("CONRADO FERNANDO, JR. PETITIONER , VS. PEOPLE OF THE PHILIPPINES, RESPONDENT .", True),
    ("THE PEOPLE OF THE PHILIPPINE ISLANDS, PLAINTIFF AND APPELLEE, VS. JUAN DELA CRUZ", True),
    ("REPUBLIC OF THE PHILIPPINES, PETITIONER, VS. HEIRS OF ROGELIO P. LAUDES", False),
    ("NOW TELECOM COMPANY, INC., PETITIONER, VS. NATIONAL TELECOMMUNICATIONS COMMISSION", False),
])
def test_is_criminal_title(title, expected):
    assert cd.is_criminal_title(title) is expected


def test_parse_month_listing_reads_every_entry():
    decisions = cd.parse_month_listing(LISTING.read_bytes())
    assert len(decisions) > 20
    first = decisions[0]
    assert first["docket"] == "G.R. No. 262600"
    assert first["title"].startswith("PEOPLE OF THE PHILIPPINES")
    assert first["date"] == "January 31, 2024"
    assert first["url"].endswith("/showdocs/1/69487")


def test_criminal_filter_keeps_people_cases_only():
    decisions = cd.parse_month_listing(LISTING.read_bytes())
    criminal = [d for d in decisions if cd.is_criminal_title(d["title"])]
    assert 0 < len(criminal) < len(decisions)
    assert not any("NOW TELECOM" in d["title"] for d in criminal)


# --------------------------------------------------------------- (b) download

def test_download_uses_cache_without_network(tmp_path):
    cached = tmp_path / "elib_69487.html"
    cached.write_bytes(RAPE_CASE.read_bytes())
    html = cd.download_decision(f"{cd.BASE}/showdocs/1/69487", cache_dir=tmp_path)
    assert html == RAPE_CASE.read_bytes()


def test_doc_id_rejects_other_urls():
    with pytest.raises(ValueError):
        cd.doc_id("https://lawphil.net/judjuris/juri2024/jan2024/gr_262600_2024.html")


# -------------------------------------------------------------- (c) plain text

@pytest.mark.parametrize("path", DECISIONS, ids=lambda p: p.stem)
def test_extract_removes_footnotes(path):
    paragraphs = cd.extract_paragraphs(path.read_bytes())
    assert len(paragraphs) > 10
    # No footnote markers left. On the site they touch the word before them
    # ("Decision[3]"), unlike pinpoint cites inside quotes ("at [85]").
    assert not any(re.search(r"[^\s(]\[\d+\]", p.text) for p in paragraphs)
    # The text ends with the decision itself, not with the footnote list.
    tail = " ".join(p.text for p in paragraphs[-6:])
    assert "SO ORDERED" in tail
    # Footnote lines often start with "Id. at" or "Rollo, p."; none should remain
    # as whole paragraphs.
    assert not any(re.match(r"(Id\.|Rollo,|CA rollo,)", p.text) for p in paragraphs)


def test_extract_keeps_paragraph_order_and_flags_quotes():
    paragraphs = cd.extract_paragraphs(RAPE_CASE.read_bytes())
    texts = [p.text for p in paragraphs]
    assert texts[0].startswith("The moral ascendancy of the common law father")
    assert paragraphs[0].quoted is False
    # The Informations are quoted inside a <blockquote> in the HTML.
    information = next(p for p in paragraphs if p.text.startswith("That on or about the 24th day"))
    assert information.quoted is True
    # Reading order: the charge comes before the ruling, the ruling before SO ORDERED.
    assert texts.index(information.text) < texts.index("SO ORDERED.")
    # The black boxes that hide places are replaced with a neutral token.
    assert "[REDACTED]" in information.text


def test_extract_drops_separate_opinions():
    # This page has a concurring and dissenting opinion after the footnotes.
    html = (SAMPLES / "elibrary_GR-271154_2025-02-24_murder.html").read_bytes()
    assert b"CONCURRING AND DISSENTING OPINION" in html
    assert "CONCURRING AND DISSENTING OPINION" not in cd.extract_text(html)


def test_extract_reads_text_split_across_divs():
    # En Banc decision whose footnotes sit in a later sibling <div>.
    html = (SAMPLES / "elibrary_GR-262846_2025-02-18_rape.html").read_bytes()
    text = cd.extract_text(html)
    assert "SO ORDERED" in text
    assert "This pinpoint citation refers to the copy" not in text  # last footnote
    assert "Source: Supreme Court E-Library" not in text  # site footer


def test_extract_refuses_unknown_layout():
    # Lawphil pages use a different layout; the extractor must not guess.
    lawphil = (SAMPLES / "lawphil_GR-262600_2024-01-31_rape.html").read_bytes()
    with pytest.raises(ValueError):
        cd.extract_paragraphs(lawphil)


def test_extract_text_can_drop_quotes():
    html = RAPE_CASE.read_bytes()
    with_quotes = cd.extract_text(html)
    without_quotes = cd.extract_text(html, keep_quotes=False)
    assert "Contrary to law." in with_quotes
    assert "Contrary to law." not in without_quotes
    assert len(without_quotes) < len(with_quotes)


def test_the_case_heading_is_read_from_the_page():
    from collect_decisions import decision_heading

    html = b"""<H2>SECOND DIVISION</H2><H2 style='x'>[ G.R. No. 271191, June 02, 2026 ]</H2>
    <H3>PEOPLE OF THE PHILIPPINES, PLAINTIFF-APPELLEE, VS. JUAN DELA CRUZ <i>Y</i> REYES, ACCUSED-APPELLANT.<br><br>D E C I S I O N</H3>
    <div align="justify">Text.</div>"""

    assert decision_heading(html) == {
        "docket": "G.R. No. 271191", "date": "June 02, 2026",
        "title": "PEOPLE OF THE PHILIPPINES, PLAINTIFF-APPELLEE, VS. JUAN DELA CRUZ Y REYES, ACCUSED-APPELLANT.",
    }


def test_a_page_without_a_case_heading_gives_empty_fields():
    from collect_decisions import decision_heading

    assert decision_heading(b"<p>Nothing here</p>") == {"docket": "", "date": "", "title": ""}


def test_a_decision_is_returned_even_when_it_cannot_be_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "_polite_get", lambda url: b"<html></html>")
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("")

    url = "https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/98765"

    assert cd.download_decision(url, cache_dir=not_a_folder) == b"<html></html>"
