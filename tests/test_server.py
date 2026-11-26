import pytest
from fastapi.testclient import TestClient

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
