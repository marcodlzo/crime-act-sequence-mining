"""The prototype as a web app for Vercel. On your own computer, run src/server.py instead."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from server import create_app

app = create_app()
