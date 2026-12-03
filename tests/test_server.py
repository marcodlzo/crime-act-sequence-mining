import pytest
from fastapi.testclient import TestClient

import server
from collect_decisions import extract_paragraphs
from server import create_app

RESULT = {"narrative_sentences": 2, "sequence": [{"sentence_index": 0, "sentence": "x", "acts": ["STABBING"]}],
          "prediction": None, "verdict": {"final_offenses": [], "lower_court_offenses": [], "acquitted": False}}
FINDINGS = {"patterns": [], "prediction": []}


class FakeAnalyzer:
    def __init__(self):
        self.seen = []

    def analyze(self, paragraphs):
        self.seen.append(paragraphs)
        return RESULT


@pytest.fixture
def analyzer():
    return FakeAnalyzer()


@pytest.fixture
def client(analyzer):
    app = create_app(load_analyzer=lambda: analyzer, load_findings=lambda: FINDINGS,
                     fetch_decision=lambda url: b"<html><body><div align='JUSTIFY'>The accused stabbed him.</div></body></html>")
    with TestClient(app) as client:
        yield client


def test_pasted_text_is_analyzed(client, analyzer):
    response = client.post("/api/analyze-text", json={"text": "The accused stabbed the victim.\n\nHe fled."})

    assert response.status_code == 200
    assert response.json() == RESULT
    assert [p.text for p in analyzer.seen[0]] == ["The accused stabbed the victim.", "He fled."]


def test_empty_text_is_rejected(client):
    assert client.post("/api/analyze-text", json={"text": "   "}).status_code == 400


def test_a_url_outside_the_sc_e_library_is_rejected(client):
    response = client.post("/api/analyze-url", json={"url": "https://example.com/showdocs/1/123"})

    assert response.status_code == 400
    assert "elibrary.judiciary.gov.ph" in response.json()["detail"]


def test_an_e_library_decision_url_is_fetched_and_analyzed(client):
    response = client.post("/api/analyze-url", json={"url": "https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/98765"})

    assert response.status_code == 200


def test_findings_are_served(client):
    assert client.get("/api/findings").json() == FINDINGS


def test_home_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


LINK = "https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/98765"


def client_that_fetches(fetch, known_ids=frozenset()):
    app = create_app(load_analyzer=FakeAnalyzer, load_findings=lambda: FINDINGS, fetch_decision=fetch, load_known_ids=lambda: known_ids)
    return TestClient(app)


PAGE = (b"<html><body><H2>[ G.R. No. 1, June 02, 2026 ]</H2><H3>PEOPLE VS. X<br>DECISION</H3>"
        b"<div align='JUSTIFY'>The accused stabbed him.</div></body></html>")


def test_a_linked_decision_comes_with_its_case_details():
    with client_that_fetches(lambda url: PAGE) as client:
        case = client.post("/api/analyze-url", json={"url": LINK}).json()["case"]

    assert case == {"docket": "G.R. No. 1", "date": "June 02, 2026", "title": "PEOPLE VS. X", "url": LINK, "in_study": False}


def test_a_decision_from_the_study_is_marked_as_not_new():
    with client_that_fetches(lambda url: PAGE, known_ids={"98765"}) as client:
        assert client.post("/api/analyze-url", json={"url": LINK}).json()["case"]["in_study"] is True


def test_no_internet_gives_a_plain_message():
    import requests

    def offline(url):
        raise requests.ConnectionError("HTTPSConnectionPool(host=...) Max retries exceeded")

    with client_that_fetches(offline) as client:
        response = client.post("/api/analyze-url", json={"url": LINK})

    assert response.status_code == 502
    assert "internet" in response.json()["detail"]
    assert "HTTPSConnectionPool" not in response.json()["detail"]


def test_a_link_without_a_decision_number_is_rejected():
    with client_that_fetches(lambda url: PAGE) as client:
        response = client.post("/api/analyze-url", json={"url": "https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/"})

    assert response.status_code == 400


def test_demo_cases_are_listed_with_links_to_2026_decisions(client):
    cases = client.get("/api/demo-cases").json()

    assert len(cases) >= 4
    assert all(c["name"] and c["date"].endswith("2026") and "/showdocs/1/" in c["url"] for c in cases)


def test_the_demo_decisions_open_without_the_e_library(client, monkeypatch):
    def offline(url):
        raise AssertionError("the E-Library should not be needed")

    monkeypatch.setattr(server, "download_decision", offline)

    for case in client.get("/api/demo-cases").json():
        assert extract_paragraphs(server.fetch_from_e_library(case["url"]))


def test_any_other_decision_is_downloaded(monkeypatch):
    monkeypatch.setattr(server, "download_decision", lambda url: b"downloaded")

    assert server.fetch_from_e_library("https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/98765") == b"downloaded"
