"""Import listings from CSV/Excel: map columns, validate, clean and flag problems."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import AREAS_PATH, FINISHING, LISTING_TYPES

CANONICAL = ["listing_id", "listing_type", "property_type", "area", "city", "area_m2", "bedrooms", "bathrooms",
             "finishing", "compound", "listing_date", "price_egp", "lat", "lon"]
REQUIRED = ["listing_type", "property_type", "area", "area_m2", "price_egp"]

# Common column names seen in listing exports (lower-case, no spaces) -> canonical name
ALIASES = {
    "listing_id": ["listing_id", "id", "listingid", "ad_id", "ref"],
    "listing_type": ["listing_type", "purpose", "offer_type", "for", "sale_rent", "transaction_type"],
    "property_type": ["property_type", "type", "propertytype", "unit_type", "category"],
    "area": ["area", "district", "neighborhood", "neighbourhood", "location", "compound_area", "region"],
    "city": ["city", "governorate", "town"],
    "area_m2": ["area_m2", "size", "size_sqm", "sqm", "area_sqm", "builtup_area", "built_up_area", "space", "m2"],
    "bedrooms": ["bedrooms", "beds", "rooms", "bedroom"],
    "bathrooms": ["bathrooms", "baths", "bathroom"],
    "finishing": ["finishing", "furnished", "finish", "finishing_type"],
    "compound": ["compound", "in_compound", "is_compound"],
    "listing_date": ["listing_date", "date", "posted_date", "date_posted", "created_at"],
    "price_egp": ["price_egp", "price", "price_(egp)", "amount", "asking_price"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "lng", "longitude"],
}


class ImportProblem(ValueError):
    pass


def _norm(name: str) -> str:
    return re.sub(r"\s+", "_", str(name).strip().lower())


def suggest_mapping(columns, sample: pd.DataFrame | None = None) -> dict[str, str]:
    """canonical name -> source column, for columns we can recognise.

    "Area" is ambiguous in Egyptian listing exports: sometimes the district, sometimes
    the size in m². When a sample is given and the column is mostly numbers, it is
    treated as size, and the city/location column becomes the area."""
    lookup = {_norm(c): c for c in columns}
    mapping = {}
    for canon, names in ALIASES.items():
        for n in names:
            if n in lookup and lookup[n] not in mapping.values():
                mapping[canon] = lookup[n]
                break
    if sample is not None and "area" in mapping and "area_m2" not in mapping:
        col = sample[mapping["area"]]
        if _to_number(col).notna().mean() > 0.8:
            mapping["area_m2"] = mapping.pop("area")
            if "city" in mapping:
                mapping["area"] = mapping.pop("city")
    return mapping


def _to_number(s: pd.Series) -> pd.Series:
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype(str).str.replace(r"[,\s]|EGP|egp|جنيه|m2|sqm|م2", "", regex=True)
        s = s.replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(s, errors="coerce")


def _listing_type(v) -> str | float:
    v = str(v).strip().lower()
    if v in ("sale", "sell", "buy", "for sale", "بيع", "primary", "resale"):
        return "sale"
    if v in ("rent", "rental", "for rent", "lease", "إيجار", "ايجار"):
        return "rent"
    return np.nan


def _finishing(v) -> str | float:
    v = str(v).strip().lower()
    if not v or v == "nan":
        return np.nan
    if "furnish" in v and not v.startswith("un") and "no" not in v:
        return "furnished"
    if "semi" in v:
        return "semi-finished"
    if "un" in v or "core" in v or "shell" in v or v == "no":
        return "unfinished"
    if "finish" in v or "lux" in v or "super" in v or v == "yes":
        return "fully finished"
    return np.nan


def standardise(raw: pd.DataFrame, mapping: dict[str, str] | None = None, source: str = "upload",
                is_synthetic: bool = False, default_listing_type: str | None = None) -> pd.DataFrame:
    """Rename and type-convert columns. Raises ImportProblem if required fields are missing."""
    if raw is None or raw.empty:
        raise ImportProblem("The file has no rows.")
    mapping = dict(mapping or suggest_mapping(raw.columns, raw))
    if "listing_type" not in mapping and default_listing_type in LISTING_TYPES:
        raw = raw.assign(__listing_type=default_listing_type)
        mapping["listing_type"] = "__listing_type"
    missing = [c for c in REQUIRED if c not in mapping]
    if missing:
        raise ImportProblem("Could not find columns for: " + ", ".join(missing) + ". Map them by hand.")
    df = pd.DataFrame({canon: raw[src] for canon, src in mapping.items()})
    for c in CANONICAL:
        if c not in df:
            df[c] = np.nan
    df["listing_id"] = df["listing_id"].where(df["listing_id"].notna(), pd.Series([f"ROW{i}" for i in range(len(df))]))
    df["listing_id"] = df["listing_id"].astype(str)
    df["listing_type"] = df["listing_type"].map(_listing_type)
    df["property_type"] = df["property_type"].astype(str).str.strip().str.lower()
    df["area"] = df["area"].astype(str).str.strip()
    df["city"] = df["city"].astype(str).str.strip().replace({"nan": np.nan})
    for c in ("area_m2", "bedrooms", "bathrooms", "price_egp", "lat", "lon"):
        df[c] = _to_number(df[c])
    df["finishing"] = df["finishing"].map(_finishing)
    df["compound"] = df["compound"].map(lambda v: np.nan if pd.isna(v) else str(v).strip().lower() in ("1", "true", "yes", "y", "نعم"))
    df["listing_date"] = pd.to_datetime(df["listing_date"], errors="coerce")
    df["source"] = source
    df["is_synthetic"] = bool(is_synthetic)
    return df[CANONICAL + ["source", "is_synthetic"]]


def attach_geography(df: pd.DataFrame) -> pd.DataFrame:
    """Fill city and coordinates from the area reference table when they are missing."""
    ref = pd.read_csv(AREAS_PATH)
    key = ref.assign(k=ref["area"].str.lower()).set_index("k")
    k = df["area"].str.lower()
    out = df.copy()
    out["city"] = out["city"].fillna(k.map(key["city"]))
    out["governorate"] = k.map(key["governorate"])
    out["lat"] = out["lat"].fillna(k.map(key["lat"]))
    out["lon"] = out["lon"].fillna(k.map(key["lon"]))
    return out


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean listings, rejected rows with reasons).

    Rules: required values present, listing type known, 15 ≤ m² ≤ 5,000, price > 0,
    exact duplicates removed, and price-per-m² outliers (outside 3 × IQR on the log
    scale within the same area, type of listing and property type) rejected. Outliers
    are usually typing errors (an extra zero) or price-per-month vs total confusion.
    """
    reasons = pd.Series("", index=df.index)

    def flag(mask, why):
        nonlocal reasons
        reasons = reasons.where(~(mask & (reasons == "")), why)

    flag(df[REQUIRED].isna().any(axis=1) | (df["area"].isin(["", "nan"])), "missing required value")
    flag(~df["listing_type"].isin(LISTING_TYPES), "unknown listing type")
    flag((df["area_m2"] < 15) | (df["area_m2"] > 5000), "size outside 15-5,000 m²")
    flag(df["price_egp"] <= 0, "price not positive")
    flag((df["bedrooms"] < 0) | (df["bedrooms"] > 15), "bedrooms out of range")
    dup_cols = ["listing_type", "property_type", "area", "area_m2", "bedrooms", "price_egp", "listing_date"]
    flag(df.duplicated(dup_cols, keep="first"), "duplicate listing")

    ok = reasons == ""
    ppm2 = np.log(df["price_egp"] / df["area_m2"])
    grp = [df["area"], df["listing_type"], df["property_type"]]
    q1 = ppm2.where(ok).groupby(grp).transform(lambda s: s.quantile(0.25))
    q3 = ppm2.where(ok).groupby(grp).transform(lambda s: s.quantile(0.75))
    n = ppm2.where(ok).groupby(grp).transform("count")
    iqr = q3 - q1
    outlier = ok & (n >= 8) & ((ppm2 < q1 - 3 * iqr) | (ppm2 > q3 + 3 * iqr))
    flag(outlier, "price per m² outlier for its area and type")

    rejected = df[reasons != ""].assign(reason=reasons[reasons != ""])
    good = df[reasons == ""].copy()
    good["price_per_m2"] = good["price_egp"] / good["area_m2"]
    good["finishing"] = good["finishing"].where(good["finishing"].isin(FINISHING))
    return good.reset_index(drop=True), rejected.reset_index(drop=True)


def read_any(source) -> pd.DataFrame:
    name = str(getattr(source, "name", source)).lower()
    try:
        return pd.read_excel(source) if name.endswith((".xlsx", ".xls")) else pd.read_csv(source)
    except Exception as exc:  # noqa: BLE001 - shown to the user
        raise ImportProblem(f"Could not read the file: {exc}") from exc
