"""Download every criminal decision in a range of years from the SC E-Library.

Run from the project root:
    .venv/Scripts/python src/collect_all.py --from 2015 --to 2025

Safe to stop and start again: months already listed are skipped, and
decisions already downloaded are read from the cache in data/raw/decisions/.
Requests are spaced 2 seconds apart (see collect_decisions.DELAY_SECONDS).

Writes data/raw/decision_index.csv with one row per criminal decision:
doc_id, year, month, docket, title, date, url, downloaded.
"""
import argparse
import datetime
from pathlib import Path

import pandas as pd
import requests

from collect_decisions import download_decision, doc_id, list_criminal_decisions

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "raw" / "decision_index.csv"
INDEX_COLUMNS = ["doc_id", "year", "month", "docket", "title", "date", "url", "downloaded"]


def months_between(first_year, last_year, today=None):
    """(year, month) pairs from January of first_year up to the current month."""
    today = today or datetime.date.today()
    pairs = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            if (year, month) <= (today.year, today.month):
                pairs.append((year, month))
    return pairs


def load_index():
    if INDEX_PATH.exists():
        return pd.read_csv(INDEX_PATH, dtype={"doc_id": str})
    return pd.DataFrame(columns=INDEX_COLUMNS)


def save_index(index):
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(INDEX_PATH, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="first_year", type=int, default=2015)
    parser.add_argument("--to", dest="last_year", type=int, default=2025)
    args = parser.parse_args()

    index = load_index()
    listed = set(zip(index["year"].astype(int), index["month"].astype(int))) if len(index) else set()

    for year, month in months_between(args.first_year, args.last_year):
        if (year, month) in listed:
            continue
        try:
            decisions = list_criminal_decisions(year, month)
        except requests.RequestException as error:
            print(f"{year}-{month:02d}: listing failed ({error}); will retry on the next run", flush=True)
            continue

        rows = []
        for decision in decisions:
            try:
                download_decision(decision["url"])
                downloaded = True
            except requests.RequestException as error:
                print(f"  could not download {decision['url']}: {error}", flush=True)
                downloaded = False
            rows.append({"doc_id": doc_id(decision["url"]), "year": year, "month": month,
                         **{key: decision[key] for key in ["docket", "title", "date", "url"]},
                         "downloaded": downloaded})
        # A month with no criminal decisions still gets recorded, so it is not listed again.
        if not rows:
            rows.append({"doc_id": "", "year": year, "month": month, "docket": "", "title": "",
                         "date": "", "url": "", "downloaded": False})
        index = pd.concat([index, pd.DataFrame(rows, columns=INDEX_COLUMNS)], ignore_index=True)
        save_index(index)
        print(f"{year}-{month:02d}: {len(decisions)} criminal decisions", flush=True)

    real = index[index["doc_id"].fillna("") != ""]
    print(f"\nDone: {len(real)} criminal decisions, {real['downloaded'].astype(bool).sum()} downloaded")


if __name__ == "__main__":
    main()
