import pytest
from fastapi.testclient import TestClient

from estateiq.db import list_datasets, load_listings, make_session_factory
from estateiq.service import import_file


@pytest.fixture()
def factory(tmp_path, raw):
    path = tmp_path / "raw.csv"
    raw.to_csv(path, index=False)
    f = make_session_factory(f"sqlite:///{tmp_path / 'e.db'}")
    with f() as s:
        import_file(s, path, "Synthetic test", "generated in tests", "n/a", is_synthetic=True)
    return f


def test_dataset_provenance_and_reimport(factory, raw, tmp_path):
    with factory() as s:
        ds = list_datasets(s)
        assert len(ds) == 1 and bool(ds.iloc[0]["is_synthetic"]) and ds.iloc[0]["rows_rejected"] > 0
        n = len(load_listings(s))
        path = tmp_path / "again.csv"
        raw.to_csv(path, index=False)
        import_file(s, path, "Synthetic test", "again", "n/a", is_synthetic=True)  # same name replaces
        assert len(list_datasets(s)) == 1 and len(load_listings(s)) == n


@pytest.fixture()
def client(factory, monkeypatch, tmp_path):
    from estateiq import api, service

    monkeypatch.setattr(api, "sessions", lambda: factory)
    real = service.get_models
    monkeypatch.setattr(api, "get_models", lambda df, key="": real(df, cache_dir=tmp_path / "models", key=key))
    return TestClient(api.app)


def test_api(client):
    assert client.get("/health").json()["status"] == "ok"
    areas = client.get("/areas").json()
    assert areas["synthetic_data"] is True and len(areas["areas"]) > 10
    cmp = client.get("/compare", params={"area_a": "Maadi", "area_b": "Zamalek"}).json()
    assert "p_value" in cmp
    assert client.get("/compare", params={"area_a": "Maadi", "area_b": "Atlantis"}).status_code == 422
    body = {"listing_type": "sale", "property_type": "apartment", "area": "Maadi", "area_m2": 150, "bedrooms": 3,
            "bathrooms": 2, "finishing": "fully finished", "compound": True}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    out = r.json()
    lo, hi = out["range_80pct_egp"]
    assert lo < out["predicted_price_egp"] < hi and len(out["comparables"]) == 5 and out["synthetic_data"]
    assert client.post("/predict", json=body | {"area": "Atlantis"}).status_code == 422
    assert client.post("/predict", json=body | {"area_m2": 5}).status_code == 422
    assert client.post("/predict", json=body | {"property_type": "castle"}).status_code == 422
    assert len(client.get("/rental-yield").json()) > 5


def test_cli(tmp_path, monkeypatch, raw):
    from estateiq import cli

    monkeypatch.setattr(cli, "DB_URL", f"sqlite:///{tmp_path / 'c.db'}")
    src = tmp_path / "mine.csv"
    raw.head(400).to_csv(src, index=False)
    assert cli.main(["import", str(src), "--name", "Mine", "--source", "test", "--licence", "own data"]) == 0
    assert cli.main(["report", "--out", str(tmp_path / "rep")]) == 0
    assert (tmp_path / "rep" / "market_report.html").exists()
    assert cli.main(["import", str(tmp_path / "nope.csv"), "--name", "x", "--source", "s", "--licence", "l"]) == 1
