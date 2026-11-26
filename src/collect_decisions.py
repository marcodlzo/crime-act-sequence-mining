"""Collect Philippine Supreme Court criminal decisions from the SC E-Library.

Source: https://elibrary.judiciary.gov.ph (run by the Supreme Court Library
Services). Court decisions are government works, so no copyright subsists in
them (RA 8293, Section 176.1).

Three steps live here:
  (a) list_criminal_decisions(year, month)  -> decision URLs for one month
  (b) download_decision(url)                -> raw HTML, cached on disk
  (c) extract_paragraphs(html)              -> body text, footnotes removed

The site has no robots.txt and no terms of use page, but every page carries
<meta name="robots" content="noindex,nofollow">. So we stay slow (one request
every 2 seconds), send a generic User-Agent with no personal details, cache
everything so no page is fetched twice, and never republish the full texts.
"""

import calendar
import re
import time
from pathlib import Path
from typing import NamedTuple

import requests
from bs4 import BeautifulSoup, NavigableString

BASE = "https://elibrary.judiciary.gov.ph/thebookshelf"
ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw" / "decisions"

# Generic name, no personal details, as agreed for the project.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; student-research-crawler/0.1; non-commercial)"}
DELAY_SECONDS = 2.0  # at most one request every 2 seconds

# The People of the Philippines is always a party in a criminal case, either as
# plaintiff-appellee (appeals) or as respondent (petitions by the accused).
# Decisions before 1946 say "Philippine Islands" instead.
CRIMINAL_TITLE = re.compile(r"\bPEOPLE OF THE PHILIPPINE(?:S|\s+ISLANDS)\b", re.I)

# E-Library footnote markers look like <sup style="color:red">[12]</sup>.
# Unnumbered notes use asterisks (<sup>*</sup>, <sup>**</sup>).
FOOTNOTE_MARK = re.compile(r"^\s*(\[\d+\]|\*+)\s*$")

# Tags that start a new paragraph when we flatten the HTML to text.
BLOCK_TAGS = ["p", "div", "blockquote", "center", "h1", "h2", "h3", "h4",
              "li", "tr", "table", "ul", "ol", "dir"]

# Private-use characters mark where a <blockquote> opens and closes, so the
# paragraph loop can tell quoted text (laws, Informations, testimony) from
# the court's own words.
QUOTE_ON, QUOTE_OFF = "\ue000", "\ue001"

_last_request = 0.0


class Paragraph(NamedTuple):
    text: str
    quoted: bool  # True when the paragraph sits inside a <blockquote>


def _polite_get(url: str) -> bytes:
    """GET a page, but never faster than one request per DELAY_SECONDS."""
    global _last_request
    wait = DELAY_SECONDS - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    try:
        response = requests.get(url, headers=HEADERS, timeout=60)
    finally:
        _last_request = time.monotonic()
    response.raise_for_status()
    return response.content


# ---------------------------------------------------------------- (a) listing

def month_listing_url(year: int, month: int) -> str:
    # The site uses English month abbreviations, e.g. .../docmonth/Jan/2024/1.
    # The trailing 1 is the "Decisions / Signed Resolutions" shelf.
    return f"{BASE}/docmonth/{calendar.month_abbr[month]}/{year}/1"


def is_criminal_title(title: str) -> bool:
    return bool(CRIMINAL_TITLE.search(title))


def parse_month_listing(html: bytes) -> list[dict]:
    """Read every decision on a month page. Each <li> holds one link whose
    <strong> is the docket number, <small> is the case title and the text
    after it is the promulgation date."""
    soup = BeautifulSoup(html, "lxml")
    decisions = []
    for link in soup.select('a[href*="/showdocs/1/"]'):
        docket = link.find("strong")
        title = link.find("small")
        date = title.next_sibling if title else None
        decisions.append({
            "url": link["href"],
            "docket": _clean(docket.get_text(" ")) if docket else "",
            "title": _clean(title.get_text(" ")) if title else _clean(link.get_text(" ")),
            "date": _clean(str(date)) if isinstance(date, NavigableString) else "",
        })
    return decisions


def list_criminal_decisions(year: int, month: int) -> list[dict]:
    """Criminal decisions promulgated in one month, newest first (site order)."""
    html = _polite_get(month_listing_url(year, month))
    return [d for d in parse_month_listing(html) if is_criminal_title(d["title"])]


# --------------------------------------------------------------- (b) download

