"""Project folders, in one place."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"          # inputs: fixtures, the verifier dataset, consolidated knowledge
RESULTS = ROOT / "results"    # reports and cached model answers behind them
DOCS = ROOT / "docs"          # browser demo and images
ROBOFAC_DATA = Path(os.environ.get("ROBOFAC_DATA", ROOT / "robofac_data"))   # see robofac/download.py
