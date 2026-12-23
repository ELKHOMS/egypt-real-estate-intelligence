import io

import numpy as np
import pandas as pd
import pytest

from estateiq import ingest


def test_mapping_handles_common_names_and_ambiguous_area():
    raw = pd.DataFrame({"Type": ["Apartment"] * 5, "Price": ["1,200,000"] * 5, "Bedrooms": [2] * 5, "Bathrooms": [1] * 5,
                        "Area": [120, 130, 140, 150, 160], "Furnished": ["No"] * 5, "City": ["New Cairo"] * 5})
    m = ingest.suggest_mapping(raw.columns, raw)
    assert m["area_m2"] == "Area" and m["area"] == "City" and m["price_egp"] == "Price"
    std = ingest.standardise(raw, m, default_listing_type="sale")
    assert std["price_egp"].iloc[0] == 1_200_000 and (std["listing_type"] == "sale").all()
    assert std["finishing"].iloc[0] == "unfinished"


def test_missing_required_columns_reported():
    with pytest.raises(ingest.ImportProblem, match="price_egp"):
        ingest.standardise(pd.DataFrame({"type": ["villa"], "district": ["Maadi"], "size": [200], "purpose": ["sale"]}))
    with pytest.raises(ingest.ImportProblem, match="no rows"):
        ingest.standardise(pd.DataFrame())


def test_value_normalisation():
    raw = pd.DataFrame({"purpose": ["For Sale", "إيجار", "lease", "gift"], "type": ["Villa"] * 4, "district": ["Maadi"] * 4,
                        "size": ["200 m2", "150", "90", "100"], "price": ["5,000,000 EGP", "20000", "15000", "1"],
                        "finishing": ["Super Lux", "semi finished", "Furnished", "core & shell"]})
    std = ingest.standardise(raw)
    assert std["listing_type"].tolist()[:3] == ["sale", "rent", "rent"] and pd.isna(std["listing_type"].iloc[3])
    assert std["area_m2"].tolist() == [200, 150, 90, 100] and std["price_egp"].iloc[0] == 5_000_000
    assert std["finishing"].tolist() == ["fully finished", "semi-finished", "furnished", "unfinished"]
    assert std["property_type"].iloc[0] == "villa"


def test_cleaning_catches_planted_problems(raw):
    std = ingest.attach_geography(ingest.standardise(raw, is_synthetic=True))
    good, rejected = ingest.clean(std)
    reasons = rejected["reason"].value_counts()
    assert reasons.get("duplicate listing", 0) >= 35
    assert reasons.get("size outside 15-5,000 m²", 0) == 10
    # most of the 25 rows with two extra zeros in the price are caught (small groups can hide a few)
    planted = rejected["listing_id"].str.endswith("-X").sum()
    assert planted >= 18
    assert (good["price_per_m2"] > 0).all() and not good["listing_id"].str.endswith("-T").any()
    assert len(good) + len(rejected) == len(std)


def test_geography_filled_from_reference(raw):
    std = ingest.standardise(raw.drop(columns=["lat", "lon", "city"]))
    geo = ingest.attach_geography(std)
    assert geo["lat"].notna().all() and geo["city"].notna().all()
    assert geo.loc[geo["area"] == "Hurghada", "governorate"].iloc[0] == "Red Sea"


def test_read_any_excel_and_bad_file(tmp_path):
    df = pd.DataFrame({"a": [1, 2]})
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    buf.seek(0)
    buf.name = "x.xlsx"
    assert ingest.read_any(buf).shape == (2, 1)
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not excel")
    with pytest.raises(ingest.ImportProblem):
        ingest.read_any(bad)


def test_synthetic_rows_are_marked(raw):
    assert raw["is_synthetic"].all() and raw["listing_id"].str.startswith("SYN").all()
    assert np.isin(raw["listing_type"].unique(), ["sale", "rent"]).all()
