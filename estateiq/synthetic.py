"""SYNTHETIC sample listings for demos and tests.

!!! These are NOT market prices. !!!
Every price is produced by a made-up formula with random noise. Area "levels" are
arbitrary numbers chosen only so that districts differ from each other; they were
not taken from any listing site, report or survey. Every row carries
`is_synthetic = True` and the app shows a warning whenever this data is loaded.
Load real data (your own export, or a dataset you have the right to use) with
`python -m estateiq import <file>`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AREAS_PATH

TYPE_MULT = {"apartment": 1.0, "duplex": 1.08, "penthouse": 1.15, "studio": 1.05, "townhouse": 1.2,
             "twin house": 1.28, "villa": 1.4, "chalet": 1.1}
TYPE_SIZE = {"apartment": (140, 40), "duplex": (240, 50), "penthouse": (200, 45), "studio": (60, 12),
             "townhouse": (260, 50), "twin house": (300, 60), "villa": (420, 120), "chalet": (110, 30)}
FINISH_MULT = {"unfinished": 0.82, "semi-finished": 0.92, "fully finished": 1.0, "furnished": 1.12}


def generate(n: int = 6000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    areas = pd.read_csv(AREAS_PATH)
    # arbitrary synthetic level per area (NOT a market price)
    level = dict(zip(areas["area"], np.round(rng.uniform(0.6, 2.2, len(areas)), 3), strict=True))
    coastal = {"North Coast (Sahel)", "New Alamein", "Ain Sokhna", "Hurghada", "Agami", "Miami (Alexandria)"}
    rows = []
    months = pd.date_range("2023-01-01", "2025-12-01", freq="MS")
    for i in range(n):
        a = areas.iloc[rng.integers(len(areas))]
        types = ["chalet", "villa", "twin house", "apartment"] if a["area"] in coastal else \
            ["apartment", "apartment", "apartment", "duplex", "penthouse", "studio", "townhouse", "twin house", "villa"]
        ptype = types[rng.integers(len(types))]
        mu, sd = TYPE_SIZE[ptype]
        size = float(np.clip(rng.normal(mu, sd), 30, 1500).round())
        beds = int(np.clip(round(size / 65 + rng.normal(0, 0.6)), 1 if ptype != "studio" else 0, 7))
        if ptype == "studio":
            beds = 0
        baths = int(np.clip(round(max(beds, 1) * 0.8 + rng.normal(0, 0.5)), max(1, beds // 2), 6))
        finishing = rng.choice(list(FINISH_MULT), p=[0.15, 0.2, 0.45, 0.2])
        compound = bool(rng.random() < (0.85 if ptype in ("villa", "twin house", "townhouse", "chalet") else 0.45))
        listing_type = "rent" if rng.random() < 0.3 else "sale"
        month = months[rng.integers(len(months))]
        t = (month.year - 2023) * 12 + month.month - 1
        trend = 1.022 ** t  # synthetic monthly drift
        ppm2 = 20_000 * level[a["area"]] * TYPE_MULT[ptype] * FINISH_MULT[finishing] * (1.08 if compound else 1.0) * trend
        ppm2 *= size ** -0.06 * 1.35  # larger units slightly cheaper per m2
        ppm2 *= rng.lognormal(0, 0.18)
        price = ppm2 * size
        if listing_type == "rent":
            price = price * rng.uniform(0.045, 0.085) / 12  # monthly rent from a synthetic yield
        rows.append({
            "listing_id": f"SYN-{i:05d}", "listing_type": listing_type, "property_type": ptype,
            "area": a["area"], "city": a["city"], "governorate": a["governorate"],
            "area_m2": size, "bedrooms": beds, "bathrooms": baths, "finishing": finishing, "compound": compound,
            "listing_date": (month + pd.Timedelta(days=int(rng.integers(0, 28)))).date().isoformat(),
            "price_egp": float(round(price, -3 if listing_type == "sale" else -2)),
            "lat": float(a["lat"] + rng.normal(0, 0.012)), "lon": float(a["lon"] + rng.normal(0, 0.012)),
            "is_synthetic": True,
        })
    df = pd.DataFrame(rows)
    # a few realistic data problems for the cleaning step to catch
    dup = df.sample(40, random_state=seed)
    bad = df.sample(25, random_state=seed + 1).assign(price_egp=lambda d: d["price_egp"] * 100)  # extra zeros typed
    tiny = df.sample(10, random_state=seed + 2).assign(area_m2=8.0)
    return pd.concat([df, dup, bad.assign(listing_id=bad["listing_id"] + "-X"), tiny.assign(listing_id=tiny["listing_id"] + "-T")],
                     ignore_index=True)
