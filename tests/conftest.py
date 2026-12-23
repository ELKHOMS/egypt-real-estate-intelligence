import pytest

from estateiq import ingest
from estateiq.synthetic import generate


@pytest.fixture(scope="session")
def raw():
    return generate(n=2500, seed=5)


@pytest.fixture(scope="session")
def listings(raw):
    std = ingest.attach_geography(ingest.standardise(raw, is_synthetic=True))
    good, _ = ingest.clean(std)
    return good


@pytest.fixture(scope="session")
def sale_model(listings):
    from estateiq.model import train

    return train(listings, "sale")
