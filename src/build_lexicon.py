"""Build the offense lexicon from the Revised Penal Code, Book Two.

Run from the project root:
    .venv/Scripts/python src/build_lexicon.py

Reads data/external/rpc_wipo.html, the Revised Penal Code (Act No. 3815) as
published on WIPO Lex (https://www.wipo.int/wipolex/en/legislation/details/3465).
The link labeled PDF on that page returns this HTML page, which holds the
full text of the Act.

Writes:
  data/lexicon/lexicon.csv            alias, label, category, source, ngram_len
  data/lexicon/book_two_articles.csv  every Book Two article title, and whether
                                      and how it went into the lexicon

How the lexicon is made:
  1. Every Book Two article heading ("Art. 248. Murder. —") is read with a
     regular expression, together with the Title it falls under, which
     becomes its category ("crimes against persons").
  2. The title is cleaned into a lowercase alias: "Who are guilty of robbery"
     becomes "robbery", and "Swindling (estafa)" becomes "swindling" and
     "estafa".
  3. RPC_OFFENSES lists the articles that define an offense, the label each
     one maps to, and the extra names courts use for it, such as "robbery
     with homicide". Articles that only set penalties, give definitions, or
     were repealed are left out; book_two_articles.csv says why.
  4. Offenses from special penal laws that are common in Supreme Court
     decisions, such as the sale of dangerous drugs, are added with the
     category "special penal laws".
"""
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RPC_SOURCE_PATH = ROOT / "data" / "external" / "rpc_wipo.html"
OUT_DIR = ROOT / "data" / "lexicon"

COLUMNS = ["alias", "label", "category", "source", "ngram_len"]
SPECIAL_LAWS_CATEGORY = "special penal laws"
# Aliases made from article titles longer than this are dropped, because
# courts shorten them. Longer names that courts do write in full, such as
# "reckless imprudence resulting in homicide", are listed by hand.
MAX_TITLE_ALIAS_WORDS = 6

ARTICLE_HEADING = re.compile(r"^(\[?)(?:Art\.|Article)\s*(\d+(?:-[A-Z])?)\.\s*(.+?)\s*\.?\s*—")
TITLE_HEADING = re.compile(r"^Title\s+[A-Z][a-z]+$")

# The WIPO text numbers Article 294 as a second Article 295.
NUMBER_FIXES = {("295", "Robbery with violence against or intimidation of persons; Penalties"): "294"}

# Republic Act No. 8353 (1997) moved rape from Article 335, under crimes
# against chastity, to Article 266-A, under crimes against persons. The WIPO
# text is the older version.
MOVED_ARTICLES = {
    "335": {
        "category": "crimes against persons",
        "source": "RPC Art. 266-A (RA 8353; formerly Art. 335)",
    }
}

