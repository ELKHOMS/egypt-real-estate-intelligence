from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
AREAS_PATH = DATA_DIR / "geo" / "egypt_areas.csv"
SAMPLE_PATH = DATA_DIR / "sample" / "listings_synthetic.csv"
MODELS_DIR = ROOT / "models"
DB_URL = os.environ.get("ESTATEIQ_DB", f"sqlite:///{(DATA_DIR / 'estateiq.db').as_posix()}")

PROPERTY_TYPES = ["apartment", "duplex", "penthouse", "studio", "townhouse", "twin house", "villa", "chalet"]
LISTING_TYPES = ["sale", "rent"]
FINISHING = ["unfinished", "semi-finished", "fully finished", "furnished"]
