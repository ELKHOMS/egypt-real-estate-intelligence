import numpy as np
import pandas as pd
import pytest

from estateiq import analysis
from estateiq.model import market_trend, train
from estateiq.reports import html_report, market_sheets, to_excel_bytes


def test_area_summary_medians_match_pandas(listings):
    s = analysis.area_summary(listings, listing_type="sale").set_index("area")
    sale = listings[listings["listing_type"] == "sale"]
    for area in s.index[:5]:
        assert s.loc[area, "median_ppm2"] == pytest.approx(sale[sale["area"] == area]["price_per_m2"].median())
        assert s.loc[area, "p25_ppm2"] <= s.loc[area, "median_ppm2"] <= s.loc[area, "p75_ppm2"]
    assert (s["listings"] >= analysis.MIN_N).all()


def test_filters(listings):
    f = analysis.filter_listings(listings, listing_type="rent", property_types=["villa"], min_m2=200, bedrooms=[3, 4])
    assert (f["listing_type"] == "rent").all() and (f["property_type"] == "villa").all()
    assert (f["area_m2"] >= 200).all() and f["bedrooms"].isin([3, 4]).all()


def test_compare_areas_identical_vs_different():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "listing_type": "sale", "property_type": "apartment",
        "area": ["A"] * 60 + ["B"] * 60 + ["C"] * 60,
        "price_per_m2": np.r_[rng.normal(30000, 2000, 60), rng.normal(30000, 2000, 60), rng.normal(45000, 2000, 60)],
    })
    same = analysis.compare_areas(df, "A", "B")
    diff = analysis.compare_areas(df, "A", "C")
    assert not same["significant_5pct"] and diff["significant_5pct"]
    assert diff["difference_pct"] == pytest.approx(30000 / 45000 - 1, abs=0.05)
    assert diff["prob_a_higher"] < 0.01
    with pytest.raises(ValueError, match="at least"):
        analysis.compare_areas(df, "A", "Z")


def test_rental_yield_formula():
    df = pd.DataFrame({
        "area": ["X"] * 10, "listing_type": ["sale"] * 5 + ["rent"] * 5,
        "price_per_m2": [40000] * 5 + [200] * 5,
    })
    r = analysis.rent_vs_sale(df).iloc[0]
    assert r["gross_yield"] == pytest.approx(200 * 12 / 40000)
    assert r["price_to_rent_years"] == pytest.approx(40000 / 2400)


def test_trend_and_yoy(listings):
    tr = analysis.monthly_trend(listings, "area", "sale", ["Maadi"])
    assert tr["month"].is_monotonic_increasing and (tr["listings"] >= 3).all()
    yoy = analysis.yoy_change(listings)
    # the synthetic generator adds a +2.2% monthly drift, so most areas rise year on year
    assert (yoy["change_pct"] > 0).mean() > 0.8


def test_market_trend_recovers_synthetic_drift(listings):
    sale = listings[listings["listing_type"] == "sale"]
    start = sale["listing_date"].min().to_period("M").to_timestamp()
    assert market_trend(sale, start) == pytest.approx(np.log(1.022), abs=0.004)


def test_model_beats_baseline_and_interval_is_calibrated(sale_model):
    m = sale_model.metrics
    assert m["model"]["median_ape"] < m["baseline_area_median_ppm2"]["median_ape"]
    assert 0.65 <= m["interval_80_coverage"] <= 0.95
    assert list(m["importance"])[0] in {"area_m2", "area"}


def test_prediction_and_comparables(sale_model, listings):
    row = listings[listings["listing_type"] == "sale"].iloc[[0]]
    p = sale_model.predict(row).iloc[0]
    assert p["low_80"] < p["predicted_price"] < p["high_80"]
    bigger = row.assign(area_m2=row["area_m2"] * 2)
    assert sale_model.predict(bigger).iloc[0]["predicted_price"] > p["predicted_price"]
    comps = sale_model.comparables(row.iloc[0], 5)
    assert len(comps) == 5 and (comps["area"] == row["area"].iloc[0]).all()
    assert comps["similarity_distance"].is_monotonic_increasing


def test_train_needs_enough_rows(listings):
    with pytest.raises(ValueError, match="at least 200"):
        train(listings.head(100), "sale")


def test_reports(listings):
    sheets = market_sheets(listings)
    assert {"Sale by area", "Rental yield", "Year on year"} <= set(sheets)
    assert to_excel_bytes(sheets)[:2] == b"PK"
    html = html_report(listings, synthetic=True)
    assert "Synthetic data" in html and "<table" in html
    assert "Synthetic data" not in html_report(listings, synthetic=False)
