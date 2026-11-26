import pandas as pd
import pytest

from build_lexicon import (
    RPC_SOURCE_PATH,
    build_lexicon,
    clean_title,
    read_book_two,
)

SNIPPET = """
<html><body>
<p>BOOK ONE</p>
<p>Art. 1. Time when Act takes effect. — This Code shall take effect.</p>
<p>BOOK TWO</p>
<p>CRIMES AND PENALTIES</p>
<p>Title Eight</p>
<p>CRIMES AGAINST PERSONS</p>
<p>Chapter One</p>
<p>DESTRUCTION OF LIFE</p>
<p><span>Art. 248. </span><span>Murder</span><span>. — Any person who shall kill another.</span></p>
<p>Title Ten</p>
<p>CRIMES AGAINST PROPERTY</p>
<p>Art. 295. Robbery with violence against or intimidation of persons; Penalties. — Any person guilty.</p>
<p>Art. 295. Robbery with physical injuries, committed in an uninhabited place. — If the offenses.</p>
<p>Article 134-A. Coup d'etat; How committed. — The crime of coup d'etat is a swift attack.</p>
<p>[Art. 190. Possession, preparation and use of prohibited drugs. — The penalty.]</p>
<p>Art. 195. What acts are punishable in gambling. — The penalty shall apply if the game is about to take place.<span> </span><span>Art. 196.</span><span> Importation, sale and possession of lottery tickets or advertisements. </span><span>— The penalty of arresto mayor.</span></p>
<p>FINAL PROVISIONS</p>
<p>Art. 366. Application of laws enacted prior to this Code. — Without prejudice to Article 22.</p>
</body></html>
"""


@pytest.fixture(scope="module")
def snippet_articles():
    return read_book_two(SNIPPET).set_index("article")


def test_only_book_two_articles_are_read(snippet_articles):
    assert "1" not in snippet_articles.index


def test_a_heading_split_across_tags_is_read_whole(snippet_articles):
    assert snippet_articles.loc["248", "title"] == "Murder"


def test_each_article_gets_the_title_it_falls_under_as_its_category(snippet_articles):
    assert snippet_articles.loc["248", "category"] == "crimes against persons"


def test_article_headings_written_as_article_are_read(snippet_articles):
    assert snippet_articles.loc["134-A", "title"] == "Coup d'etat; How committed"


def test_the_robbery_article_misnumbered_in_the_source_is_corrected(snippet_articles):
    assert snippet_articles.loc["294", "title"].startswith("Robbery with violence")
    assert snippet_articles.loc["295", "title"].startswith("Robbery with physical injuries")


def test_a_heading_that_starts_inside_the_previous_paragraph_is_read(snippet_articles):
    assert snippet_articles.loc["195", "title"] == "What acts are punishable in gambling"
    assert snippet_articles.loc["196", "title"] == "Importation, sale and possession of lottery tickets or advertisements"


def test_the_final_provisions_after_book_two_are_not_read(snippet_articles):
    assert "366" not in snippet_articles.index


def test_articles_in_square_brackets_are_marked_repealed(snippet_articles):
    assert snippet_articles.loc["190", "repealed"]
    assert not snippet_articles.loc["248", "repealed"]


@pytest.mark.parametrize(
    "title, aliases",
    [
        ("Murder", ["murder"]),
        ("Swindling (estafa)", ["swindling", "estafa"]),
        ("Who are guilty of robbery", ["robbery"]),
        ("Who are liable for theft", ["theft"]),
        ("When and how rape is committed", ["rape"]),
        ("Rebellion or insurrection; How committed", ["rebellion or insurrection"]),
        ("Penalty for sedition", ["sedition"]),
        ("Direct assaults", ["direct assaults"]),
        ("Vagrants and prostitutes; penalty", ["vagrants and prostitutes"]),
    ],
)
def test_clean_title_turns_a_title_into_lowercase_aliases(title, aliases):
    assert clean_title(title) == aliases


# The tests below check the lexicon built from the real Revised Penal Code page.


@pytest.fixture(scope="module")
def lexicon():
    return build_lexicon(RPC_SOURCE_PATH.read_text(encoding="utf-8"))


def test_every_book_two_article_is_read_once():
    articles = read_book_two(RPC_SOURCE_PATH.read_text(encoding="utf-8"))
    numbers = {int(article.split("-")[0]) for article in articles["article"]}
    # Articles 114 to 365, plus 134-A, 326-A, and 326-B.
    assert numbers == set(range(114, 366))
    assert len(articles) == 255


def label_of(lexicon, alias):
    return lexicon.set_index("alias").loc[alias, "label"]


def test_lexicon_has_the_columns_the_team_agreed_on(lexicon):
    assert list(lexicon.columns) == ["alias", "label", "category", "source", "ngram_len"]


def test_every_alias_is_lowercase_and_appears_once(lexicon):
    assert (lexicon["alias"] == lexicon["alias"].str.lower()).all()
    assert lexicon["alias"].is_unique


def test_ngram_len_is_the_number_of_words_in_the_alias(lexicon):
    assert (lexicon["ngram_len"] == lexicon["alias"].str.split().str.len()).all()


def test_labels_are_uppercase_with_underscores(lexicon):
    assert lexicon["label"].str.fullmatch(r"[A-Z][A-Z_]*").all()


def test_common_offenses_map_to_their_labels(lexicon):
    assert label_of(lexicon, "murder") == "MURDER"
    assert label_of(lexicon, "estafa") == "ESTAFA"
    assert label_of(lexicon, "swindling") == "ESTAFA"
    assert label_of(lexicon, "qualified theft") == "QUALIFIED_THEFT"


def test_special_complex_crimes_have_their_own_label(lexicon):
    assert label_of(lexicon, "robbery with homicide") == "ROBBERY_WITH_HOMICIDE"
    assert label_of(lexicon, "robbery") == "ROBBERY"


def test_rape_follows_its_current_article_and_category(lexicon):
    rape = lexicon.set_index("alias").loc["rape"]
    assert rape["label"] == "RAPE"
    assert "266-A" in rape["source"]
    assert rape["category"] == "crimes against persons"


def test_every_row_names_where_it_came_from(lexicon):
    assert lexicon["source"].str.match(r"(RPC Art\. |RA |PD |BP )").all()


def test_no_alias_comes_from_a_repealed_drug_article(lexicon):
    assert not lexicon["source"].str.fullmatch(r"RPC Art\. 19[0-4]").any()


def test_drug_offenses_come_from_the_dangerous_drugs_act(lexicon):
    sale = lexicon.set_index("alias").loc["illegal sale of dangerous drugs"]
    assert sale["source"] == "RA 9165"
    assert sale["category"] == "special penal laws"
