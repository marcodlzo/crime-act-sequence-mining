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

def doc_id(url: str) -> str:
    match = re.search(r"/showdocs(?:friendly)?/\d+/(\d+)", url)
    if not match:
        raise ValueError(f"Not an E-Library decision URL: {url}")
    return match.group(1)


def download_decision(url: str, cache_dir: Path = CACHE_DIR) -> bytes:
    """Return the raw HTML of one decision, downloading it only once.

    We fetch the printer-friendly page: same decision text, but without the
    site menus, so it is lighter on the server and easier to parse."""
    path = Path(cache_dir) / f"elib_{doc_id(url)}.html"
    if path.exists():
        return path.read_bytes()
    html = _polite_get(f"{BASE}/showdocsfriendly/1/{doc_id(url)}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(html)  # raw bytes, so we can re-parse later without re-downloading
    except OSError:
        pass  # The online version of the prototype cannot write files.
    return html


# -------------------------------------------------------------- (c) plain text

def _clean(text: str) -> str:
    # Collapse runs of spaces, tabs and non-breaking spaces into one space.
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _decision_body(soup: BeautifulSoup):
    """Return the element that holds the decision text.

    The text starts at the first <div align="justify"> after the case title.
    Some decisions (often En Banc ones) continue in sibling justify divs, so
    we keep the parent and only cut away the header before that first div
    (division, docket number, title, ponente)."""
    first = soup.find("div", align=re.compile(r"^justify$", re.I))
    if first is None:
        # Fail loudly: guessing on an unknown layout would quietly mix menus
        # and footnotes into the text we mine.
        raise ValueError("No E-Library decision body found in this page")
    for node in list(first.previous_siblings):
        node.extract()
    return first.parent


def decision_heading(html: bytes) -> dict:
    """Docket number, date and title from the top of the page, e.g.
    "[ G.R. No. 271191, June 02, 2026 ]". Empty strings when there is none."""
    soup = BeautifulSoup(html, "lxml")
    heading = {"docket": "", "date": "", "title": ""}
    for h2 in soup.find_all("h2"):
        match = re.match(r"\[\s*(.+),\s*([A-Z][a-z]+ \d{1,2}, \d{4})\s*\]$", _clean(h2.get_text(" ")))
        if match:
            heading["docket"], heading["date"] = match.groups()
    h3 = soup.find("h3")
    if h3:
        # The title ends at the first line break; "D E C I S I O N" follows it.
        line_break = h3.find("br")
        if line_break:
            for node in [line_break, *line_break.next_siblings]:
                node.extract()
        heading["title"] = _clean(h3.get_text(" "))
    return heading


def _drop_footnotes(body) -> None:
    """Footnotes come after the first <hr> inside the body. Remove the <hr>
    and everything after it, at every nesting level up to the body.

    Anything after the footnotes goes too: separate (concurring or
    dissenting) opinions that the site appends to the same page, and the
    site's own "Source: Supreme Court E-Library" footer. We want only the
    majority decision, because it is the one that states the facts."""
    hr = body.find("hr")
    node = hr
    while node is not None and node is not body:
        for sibling in list(node.next_siblings):
            sibling.extract()
        node = node.parent
    if hr is not None:
        hr.decompose()
    # The markers like [12] in the text point to those footnotes, so drop
    # them too. Other <sup> tags are ordinals (24<sup>th</sup>): keep the text.
    for sup in body.find_all("sup"):
        if FOOTNOTE_MARK.match(sup.get_text()):
            sup.decompose()
        else:
            sup.unwrap()


def extract_paragraphs(html: bytes) -> list[Paragraph]:
    """Decision body as paragraphs in reading order, footnotes removed.

    Quoted blocks are kept but flagged, because they hold both things we
    want (the Informations that name the offenses charged) and things we do
    not (quoted provisions of law and passages from other cases)."""
    soup = BeautifulSoup(html, "lxml")
    body = _decision_body(soup)
    _drop_footnotes(body)

    # Names of victims and places are already hidden by the Court with a
    # black box. Keep a neutral token so sentences still read correctly.
    for span in body.find_all("span", style=re.compile(r"background-color:\s*rgb\(0,\s*0,\s*0\)")):
        span.replace_with("[REDACTED]")

    for quote in body.find_all("blockquote"):
        quote.insert(0, QUOTE_ON)
        quote.append(QUOTE_OFF)
    for br in body.find_all("br"):
        br.replace_with("\n")
    for tag in body.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    paragraphs, depth = [], 0
    for line in body.get_text().split("\n"):
        quoted = depth > 0 or QUOTE_ON in line
        depth = max(0, depth + line.count(QUOTE_ON) - line.count(QUOTE_OFF))
        text = _clean(line.replace(QUOTE_ON, "").replace(QUOTE_OFF, ""))
        if text:
            paragraphs.append(Paragraph(text, quoted))
    return paragraphs


def extract_text(html: bytes, keep_quotes: bool = True) -> str:
    """Plain text, one paragraph per line, footnotes removed."""
    return "\n".join(p.text for p in extract_paragraphs(html) if keep_quotes or not p.quoted)
