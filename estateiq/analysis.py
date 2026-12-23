"""Market statistics: price per m², area comparisons, rent vs sale, trends."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

MIN_N = 5  # fewer listings than this -> the statistic is not shown


def filter_listings(df: pd.DataFrame, listing_type=None, property_types=None, areas=None, cities=None,
                    min_m2=None, max_m2=None, min_price=None, max_price=None, bedrooms=None, finishing=None,
                    compound=None, date_from=None, date_to=None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if listing_type:
        m &= df["listing_type"] == listing_type
    if property_types:
        m &= df["property_type"].isin(property_types)
    if areas:
        m &= df["area"].isin(areas)
    if cities:
        m &= df["city"].isin(cities)
    if min_m2 is not None:
        m &= df["area_m2"] >= min_m2
    if max_m2 is not None:
        m &= df["area_m2"] <= max_m2
    if min_price is not None:
        m &= df["price_egp"] >= min_price
    if max_price is not None:
        m &= df["price_egp"] <= max_price
    if bedrooms:
        m &= df["bedrooms"].isin(bedrooms)
    if finishing:
        m &= df["finishing"].isin(finishing)
    if compound is not None:
        m &= df["compound"] == compound
    if date_from is not None:
        m &= df["listing_date"] >= pd.Timestamp(date_from)
    if date_to is not None:
        m &= df["listing_date"] <= pd.Timestamp(date_to)
    return df[m]


def area_summary(df: pd.DataFrame, by=("area",), listing_type: str = "sale") -> pd.DataFrame:
    """Median, quartiles and count of price and price per m² per group. Medians, not means,
    because listing prices are skewed by a few very expensive units."""
    d = df[df["listing_type"] == listing_type]
    g = d.groupby(list(by))
    out = g.agg(listings=("price_egp", "size"), median_price=("price_egp", "median"),
                median_ppm2=("price_per_m2", "median"),
                p25_ppm2=("price_per_m2", lambda s: s.quantile(0.25)),
                p75_ppm2=("price_per_m2", lambda s: s.quantile(0.75)),
                median_m2=("area_m2", "median"),
                lat=("lat", "median"), lon=("lon", "median"))
    out["iqr_ratio"] = out["p75_ppm2"] / out["p25_ppm2"]
    out = out[out["listings"] >= MIN_N]
    return out.sort_values("median_ppm2", ascending=False).reset_index()


def compare_areas(df: pd.DataFrame, area_a: str, area_b: str, listing_type: str = "sale", property_type: str | None = None) -> dict:
    """Two-area comparison of price per m² with a Mann-Whitney U test (no normality assumption)."""
    d = df[df["listing_type"] == listing_type]
    if property_type:
        d = d[d["property_type"] == property_type]
    a, b = d[d["area"] == area_a]["price_per_m2"], d[d["area"] == area_b]["price_per_m2"]
    if len(a) < MIN_N or len(b) < MIN_N:
        raise ValueError(f"Need at least {MIN_N} listings in each area (got {len(a)} and {len(b)}).")
    stat, p = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "area_a": area_a, "area_b": area_b, "n_a": int(len(a)), "n_b": int(len(b)),
        "median_ppm2_a": float(a.median()), "median_ppm2_b": float(b.median()),
        "difference_pct": float(a.median() / b.median() - 1),
        "p_value": float(p), "significant_5pct": bool(p < 0.05),
        # probability that a random listing in A costs more per m² than one in B
        "prob_a_higher": float(stat / (len(a) * len(b))),
    }


def rent_vs_sale(df: pd.DataFrame, by=("area",)) -> pd.DataFrame:
    """Gross rental yield = (median monthly rent per m² × 12) / median sale price per m².
    A rough indicator: asking prices, not transactions, and no costs or vacancy."""
    sale = df[df["listing_type"] == "sale"].groupby(list(by))["price_per_m2"].agg(["median", "size"])
    rent = df[df["listing_type"] == "rent"].groupby(list(by))["price_per_m2"].agg(["median", "size"])
    out = sale.join(rent, lsuffix="_sale", rsuffix="_rent", how="inner")
    out = out[(out["size_sale"] >= MIN_N) & (out["size_rent"] >= MIN_N)]
    out["gross_yield"] = out["median_rent"] * 12 / out["median_sale"]
    out["price_to_rent_years"] = 1 / out["gross_yield"]
    return out.rename(columns={"median_sale": "sale_ppm2", "median_rent": "monthly_rent_ppm2",
                               "size_sale": "sale_listings", "size_rent": "rent_listings"}).sort_values(
        "gross_yield", ascending=False).reset_index()


def monthly_trend(df: pd.DataFrame, by: str | None = "area", listing_type: str = "sale", areas=None) -> pd.DataFrame:
    d = df[(df["listing_type"] == listing_type) & df["listing_date"].notna()]
    if areas:
        d = d[d["area"].isin(areas)]
    d = d.assign(month=d["listing_date"].dt.to_period("M").dt.to_timestamp())
    keys = ["month"] + ([by] if by else [])
    t = d.groupby(keys).agg(median_ppm2=("price_per_m2", "median"), listings=("price_per_m2", "size")).reset_index()
    t = t[t["listings"] >= 3]
    # 3-month rolling median smooths thin months
    if by:
        t["rolling_ppm2"] = t.groupby(by)["median_ppm2"].transform(lambda s: s.rolling(3, min_periods=1).median())
    else:
        t["rolling_ppm2"] = t["median_ppm2"].rolling(3, min_periods=1).median()
    return t


def yoy_change(df: pd.DataFrame, listing_type: str = "sale") -> pd.DataFrame:
    """Median price per m² in the last 12 months vs the 12 months before, per area."""
    d = df[(df["listing_type"] == listing_type) & df["listing_date"].notna()]
    end = d["listing_date"].max()
    recent = d[d["listing_date"] > end - pd.DateOffset(years=1)]
    prior = d[(d["listing_date"] <= end - pd.DateOffset(years=1)) & (d["listing_date"] > end - pd.DateOffset(years=2))]
    r = recent.groupby("area")["price_per_m2"].agg(["median", "size"])
    p = prior.groupby("area")["price_per_m2"].agg(["median", "size"])
    out = r.join(p, lsuffix="_last12m", rsuffix="_prior12m", how="inner")
    out = out[(out["size_last12m"] >= MIN_N) & (out["size_prior12m"] >= MIN_N)]
    out["change_pct"] = out["median_last12m"] / out["median_prior12m"] - 1
    return out.sort_values("change_pct", ascending=False).reset_index()


def price_bands(df: pd.DataFrame, listing_type: str = "sale") -> pd.DataFrame:
    d = df[df["listing_type"] == listing_type]
    if d.empty:
        return pd.DataFrame(columns=["band", "listings"])
    edges = np.unique(np.quantile(d["price_egp"], [0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    band = pd.cut(d["price_egp"], edges, include_lowest=True)
    return band.value_counts().sort_index().rename_axis("band").reset_index(name="listings").astype({"band": str})
