"""Datasets and listings in a relational database, with provenance per dataset."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, delete, insert, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(Text, default="")
    licence: Mapped[str] = mapped_column(String(200), default="")
    is_synthetic: Mapped[bool] = mapped_column(Boolean)
    rows_loaded: Mapped[int] = mapped_column(Integer)
    rows_rejected: Mapped[int] = mapped_column(Integer)
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class Listing(Base):
    __tablename__ = "listings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    listing_id: Mapped[str] = mapped_column(String(80))
    listing_type: Mapped[str] = mapped_column(String(8), index=True)
    property_type: Mapped[str] = mapped_column(String(40), index=True)
    area: Mapped[str] = mapped_column(String(120), index=True)
    city: Mapped[str | None] = mapped_column(String(80), nullable=True)
    governorate: Mapped[str | None] = mapped_column(String(80), nullable=True)
    area_m2: Mapped[float] = mapped_column(Float)
    bedrooms: Mapped[float | None] = mapped_column(Float, nullable=True)
    bathrooms: Mapped[float | None] = mapped_column(Float, nullable=True)
    finishing: Mapped[str | None] = mapped_column(String(20), nullable=True)
    compound: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    listing_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    price_egp: Mapped[float] = mapped_column(Float)
    price_per_m2: Mapped[float] = mapped_column(Float)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, index=True)


COLS = [c.name for c in Listing.__table__.columns if c.name not in ("id", "dataset_id")]


def make_session_factory(url: str):
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def save_dataset(s: Session, listings: pd.DataFrame, name: str, source: str, licence: str, is_synthetic: bool,
                 rejected: int = 0, replace_name: bool = True) -> Dataset:
    if replace_name:
        for old in s.scalars(select(Dataset).where(Dataset.name == name)).all():
            s.execute(delete(Listing).where(Listing.dataset_id == old.id))
            s.delete(old)
    ds = Dataset(name=name, source=source, licence=licence, is_synthetic=is_synthetic,
                 rows_loaded=len(listings), rows_rejected=rejected)
    s.add(ds)
    s.flush()
    df = listings.reindex(columns=COLS).copy()
    df["listing_date"] = pd.to_datetime(df["listing_date"]).dt.to_pydatetime()
    recs = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    for r in recs:
        r["dataset_id"] = ds.id
    if recs:
        s.execute(insert(Listing), recs)
    s.commit()
    return ds


def load_listings(s: Session, dataset_ids: list[int] | None = None) -> pd.DataFrame:
    stmt = select(Listing)
    if dataset_ids:
        stmt = stmt.where(Listing.dataset_id.in_(dataset_ids))
    rows = s.scalars(stmt).all()
    df = pd.DataFrame([{c: getattr(r, c) for c in ["dataset_id", *COLS]} for r in rows])
    if not df.empty:
        df["listing_date"] = pd.to_datetime(df["listing_date"])
    return df


def list_datasets(s: Session) -> pd.DataFrame:
    rows = s.scalars(select(Dataset)).all()
    return pd.DataFrame([{"id": d.id, "name": d.name, "source": d.source, "licence": d.licence, "is_synthetic": d.is_synthetic,
                          "rows_loaded": d.rows_loaded, "rows_rejected": d.rows_rejected, "imported_at": d.imported_at} for d in rows])
