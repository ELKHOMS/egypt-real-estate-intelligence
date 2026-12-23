"""REST API. Run: uvicorn estateiq.api:app --reload"""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__, analysis
from .config import DB_URL, FINISHING, PROPERTY_TYPES
from .db import list_datasets, make_session_factory
from .service import all_listings, data_key, ensure_demo, get_models

app = FastAPI(title="EstateIQ API", version=__version__)


@lru_cache(maxsize=1)
def sessions():
    f = make_session_factory(DB_URL)
    with f() as s:
        ensure_demo(s)
    return f


def listings() -> pd.DataFrame:
    with sessions()() as s:
        return all_listings(s)


class PropertyIn(BaseModel):
    listing_type: str = Field("sale", pattern="^(sale|rent)$")
    property_type: str
    area: str
    area_m2: float = Field(..., ge=15, le=5000)
    bedrooms: int = Field(2, ge=0, le=15)
    bathrooms: int = Field(1, ge=0, le=15)
    finishing: str | None = None
    compound: bool = False
    as_of: date | None = None


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/datasets")
def datasets():
    with sessions()() as s:
        df = list_datasets(s)
    return df.astype({"imported_at": str}).to_dict(orient="records")


@app.get("/areas")
def areas(listing_type: str = Query("sale", pattern="^(sale|rent)$")):
    df = listings()
    out = analysis.area_summary(df, listing_type=listing_type).round(2)
    return {"synthetic_data": bool(df["is_synthetic"].any()), "areas": out.to_dict(orient="records")}


@app.get("/compare")
def compare(area_a: str, area_b: str, listing_type: str = Query("sale", pattern="^(sale|rent)$"), property_type: str | None = None):
    try:
        return analysis.compare_areas(listings(), area_a, area_b, listing_type, property_type)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/rental-yield")
def rental_yield():
    return analysis.rent_vs_sale(listings()).round(4).to_dict(orient="records")


@app.post("/predict")
def predict(p: PropertyIn):
    if p.property_type not in PROPERTY_TYPES:
        raise HTTPException(422, f"property_type must be one of {PROPERTY_TYPES}")
    if p.finishing is not None and p.finishing not in FINISHING:
        raise HTTPException(422, f"finishing must be one of {FINISHING}")
    df = listings()
    if p.area not in set(df["area"]):
        raise HTTPException(422, f"Unknown area '{p.area}'. GET /areas for the list.")
    models = get_models(df, key=data_key(df))
    if p.listing_type not in models:
        raise HTTPException(503, f"Not enough {p.listing_type} data to train a model.")
    m = models[p.listing_type]
    geo = df[df["area"] == p.area][["lat", "lon"]].median()
    row = pd.DataFrame([{**p.model_dump(exclude={"as_of"}), "lat": geo["lat"], "lon": geo["lon"],
                         "listing_date": pd.Timestamp(p.as_of or df["listing_date"].max())}])
    pred = m.predict(row).iloc[0]
    comps = m.comparables(row.iloc[0], 5)
    return {
        "synthetic_data": bool(df["is_synthetic"].any()),
        "predicted_price_egp": round(float(pred["predicted_price"]), -3),
        "range_80pct_egp": [round(float(pred["low_80"]), -3), round(float(pred["high_80"]), -3)],
        "model_test_median_error": m.metrics["model"]["median_ape"],
        "comparables": comps.astype({"listing_date": str}).round(1).to_dict(orient="records"),
    }



