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
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analyze import RESULTS
from analyze_decision import DecisionAnalyzer, paragraphs_from_text
from collect_decisions import download_decision, extract_paragraphs
from train_models import MODEL_PATH

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
ALLOWED_HOST = "elibrary.judiciary.gov.ph"
PATTERNS_PER_OFFENSE = 5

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
    return {
        "patterns": patterns.round(3).to_dict("records"),
        "prediction": prediction[["level", "split", "model", "accuracy", "macro_f1"]].round(3).to_dict("records"),
    }


def fetch_from_e_library(url):
    return download_decision(url)


def create_app(load_analyzer=load_saved_analyzer, load_findings=load_saved_findings, fetch_decision=fetch_from_e_library):
    state = {}

    @asynccontextmanager
    async def lifespan(app):
        state["analyzer"] = load_analyzer()
        state["findings"] = load_findings()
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
        if urlparse(url).hostname != ALLOWED_HOST or "/showdocs" not in url:
            raise HTTPException(400, f"Use a decision link from {ALLOWED_HOST}, such as .../thebookshelf/showdocs/1/12345.")
        try:
            paragraphs = extract_paragraphs(fetch_decision(url))
        except Exception as error:
            raise HTTPException(502, f"Could not read that decision: {error}") from error
        return state["analyzer"].analyze(paragraphs)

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
