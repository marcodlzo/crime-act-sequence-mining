"""Web prototype: give it a decision and it shows the acts, the predicted offense, and the actual verdict.

Run from the project root, after analyze.py (or train_models.py):
    .venv/Scripts/python src/server.py
Then open http://127.0.0.1:8001 in a browser. Use --port to pick another port.

A decision can be pasted as text or given as an SC E-Library link
(https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/1/...). For the
defense, decisions from 2026 are unseen data: the models were trained on
decisions from 2015 to 2025.
"""
import argparse
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analyze import RESULTS
from analyze_decision import DecisionAnalyzer, paragraphs_from_text
from build_act_lexicon import ACTS_PATH
from build_dataset import INDEX_PATH
from collect_decisions import decision_heading, doc_id, download_decision, extract_paragraphs
from train_models import MODEL_PATH

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
DEMO_DIR = ROOT / "data" / "demo"
ALLOWED_HOST = "elibrary.judiciary.gov.ph"
PATTERNS_PER_OFFENSE = 5

# Decisions from 2026 for the demo. The models never saw them. The names leave
# out the crime, so the prediction is not given away. They were picked to show
# different outcomes, not only correct ones: in the last one the prediction is wrong.
DEMO_CASES = [
    {"name": "People v. Arena", "date": "June 2026", "doc_id": "70557"},
    {"name": "People v. Mendoza", "date": "January 2026", "doc_id": "70314"},
    {"name": "People v. Olbato", "date": "January 2026", "doc_id": "70258"},
    {"name": "People v. Sario", "date": "April 2026", "doc_id": "70371"},
    {"name": "Ramirez v. People", "date": "March 2026", "doc_id": "70452"},
]

mimetypes.add_type("font/woff2", ".woff2")


class TextInput(BaseModel):
    text: str


class UrlInput(BaseModel):
    url: str


def load_saved_analyzer():
    saved = joblib.load(MODEL_PATH)
    return DecisionAnalyzer(saved["levels"], saved["excluded"])


def load_saved_findings():
    """The study's results for the findings panel: distinctive patterns per offense, and the scores
    of the models the prototype uses."""
    patterns = pd.read_csv(RESULTS / "act_patterns_by_offense.csv")
    patterns = patterns[patterns["acts"] >= 2].groupby("offense").head(PATTERNS_PER_OFFENSE)
    prediction = pd.read_csv(RESULTS / "offense_prediction.csv")
    prediction = prediction[prediction["acts"] == "all acts"]
    acts = pd.read_csv(ACTS_PATH)
    return {
        "patterns": patterns.round(3).to_dict("records"),
        "prediction": prediction[["level", "split", "model", "accuracy", "macro_f1"]].round(3).to_dict("records"),
        "categories": dict(zip(acts["label"], acts["category"])),
    }


def load_study_ids():
    """The decisions from 2015 to 2025 that the study used, so a new one can be told apart."""
    return set(pd.read_csv(INDEX_PATH, dtype={"doc_id": str})["doc_id"].dropna())


def fetch_from_e_library(url):
    """The decision's page. The demo decisions are saved here, so they open even when the E-Library is down."""
    saved = DEMO_DIR / f"elib_{doc_id(url)}.html"
    return saved.read_bytes() if saved.exists() else download_decision(url)


def create_app(load_analyzer=load_saved_analyzer, load_findings=load_saved_findings, fetch_decision=fetch_from_e_library,
               load_known_ids=load_study_ids):
    state = {}

    @asynccontextmanager
    async def lifespan(app):
        state["analyzer"] = load_analyzer()
        state["findings"] = load_findings()
        state["known_ids"] = load_known_ids()
        yield
        state.clear()

    app = FastAPI(title="Offense sequences in Philippine Supreme Court decisions", lifespan=lifespan)

    @app.post("/api/analyze-text")
    def analyze_text(body: TextInput):
        paragraphs = paragraphs_from_text(body.text)
        if not paragraphs:
            raise HTTPException(400, "Paste the text of a decision first.")
        return state["analyzer"].analyze(paragraphs)

    @app.post("/api/analyze-url")
    def analyze_url(body: UrlInput):
        url = body.url.strip()
        # Only the SC E-Library is fetched, so the server cannot be used to reach other sites.
        usage = f"Use a decision link from {ALLOWED_HOST}, such as .../thebookshelf/showdocs/1/12345."
        if urlparse(url).hostname != ALLOWED_HOST:
            raise HTTPException(400, usage)
        try:
            number = doc_id(url)
        except ValueError as error:
            raise HTTPException(400, usage) from error
        try:
            html = fetch_decision(url)
            paragraphs = extract_paragraphs(html)
        except (requests.ConnectionError, requests.Timeout) as error:
            raise HTTPException(502, "Could not reach the E-Library. Check the internet connection, or paste the text instead.") from error
        except requests.HTTPError as error:
            raise HTTPException(502, "The E-Library could not open that decision. Check the link.") from error
        except ValueError as error:
            raise HTTPException(502, "That page has no decision text. Check the link.") from error
        case = {**decision_heading(html), "url": url, "in_study": number in state["known_ids"]}
        return {**state["analyzer"].analyze(paragraphs), "case": case}

    @app.get("/api/demo-cases")
    def demo_cases():
        return [{"name": c["name"], "date": c["date"], "url": f"https://{ALLOWED_HOST}/thebookshelf/showdocs/1/{c['doc_id']}"}
                for c in DEMO_CASES]

    @app.get("/api/findings")
    def findings():
        return state["findings"]

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
