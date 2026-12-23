"""Price prediction: gradient boosting on log price, honest evaluation, intervals and comparables."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

CAT = ["area", "property_type", "finishing"]
NUM = ["area_m2", "bedrooms", "bathrooms", "compound", "lat", "lon", "months_since_start"]
FEATURES = CAT + NUM


def _frame(df: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    X = df.reindex(columns=FEATURES).copy()
    dates = pd.to_datetime(df["listing_date"])
    X["months_since_start"] = ((dates.dt.year - start.year) * 12 + dates.dt.month - start.month).astype(float)
    X["compound"] = df["compound"].astype(float)
    for c in CAT:
        X[c] = X[c].astype(object).where(X[c].notna(), "unknown").astype(str)
    return X


def _pipeline(loss: str = "squared_error", quantile: float | None = None, seed: int = 0) -> Pipeline:
    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), CAT)],
        remainder="passthrough",
    )
    kw = {"loss": loss, "max_iter": 400, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 20,
          "l2_regularization": 0.1, "categorical_features": list(range(len(CAT))), "random_state": seed}
    if quantile is not None:
        kw["quantile"] = quantile
    return Pipeline([("pre", pre), ("gbm", HistGradientBoostingRegressor(**kw))])


def _metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {"mae_egp": float(mean_absolute_error(y_true, y_pred)), "mape": float(ape.mean()),
            "median_ape": float(np.median(ape)), "within_10pct": float((ape <= 0.10).mean()),
            "r2_log": float(r2_score(np.log(y_true), np.log(y_pred)))}


def market_trend(d: pd.DataFrame, start: pd.Timestamp) -> float:
    """Monthly growth of log price per m², estimated within areas and property types
    (so a shift in which areas get listed does not look like price growth)."""
    months = _frame(d, start)["months_since_start"].to_numpy()
    y = np.log(d["price_per_m2"].to_numpy())
    grp = d["area"].astype(str) + "|" + d["property_type"].astype(str)
    yd = y - pd.Series(y).groupby(grp.to_numpy()).transform("mean").to_numpy()
    md = months - pd.Series(months).groupby(grp.to_numpy()).transform("mean").to_numpy()
    denom = float((md**2).sum())
    return float((md * yd).sum() / denom) if denom > 0 else 0.0


@dataclass
class PriceModel:
    listing_type: str
    start: pd.Timestamp
    trend: float  # monthly log growth, added back at prediction time
    margin: float  # conformal widening of the quantile band (log scale)
    point: Pipeline
    low: Pipeline
    high: Pipeline
    train_ref: pd.DataFrame
    metrics: dict = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = _frame(df, self.start)
        shift = self.trend * X["months_since_start"].to_numpy()
        return pd.DataFrame({
            "predicted_price": np.exp(self.point.predict(X) + shift),
            "low_80": np.exp(self.low.predict(X) + shift - self.margin),
            "high_80": np.exp(self.high.predict(X) + shift + self.margin),
        }, index=df.index)

    def comparables(self, row: pd.Series, k: int = 5) -> pd.DataFrame:
        """Most similar past listings in the same area and property type."""
        ref = self.train_ref
        pool = ref[(ref["area"] == row["area"]) & (ref["property_type"] == row["property_type"])]
        if pool.empty:
            pool = ref[ref["area"] == row["area"]]
        if pool.empty:
            return pool
        dist = (np.abs(np.log(pool["area_m2"] / row["area_m2"])) * 3
                + np.abs(pool["bedrooms"].fillna(0) - (row.get("bedrooms") or 0)) * 0.3
                + (pool["finishing"].fillna("") != (row.get("finishing") or "")) * 0.3)
        cols = ["listing_id", "area", "property_type", "area_m2", "bedrooms", "finishing", "listing_date", "price_egp", "price_per_m2"]
        return pool.assign(similarity_distance=dist).nsmallest(k, "similarity_distance")[cols + ["similarity_distance"]]


def conformal_margin(X: pd.DataFrame, y: np.ndarray, dates: pd.Series, seed: int = 0, level: float = 0.8) -> float:
    """Conformalized quantile regression: fit the 10%/90% models on the earlier 80% of rows,
    measure how far the later 20% fall outside the band, and widen the band by that amount.
    Quantile models alone tend to give bands that are too narrow."""
    order = np.argsort(pd.to_datetime(dates).to_numpy(), kind="stable")
    cut = int(len(order) * 0.8)
    fit_i, cal_i = order[:cut], order[cut:]
    lo = _pipeline("quantile", 0.10, seed).fit(X.iloc[fit_i], y[fit_i]).predict(X.iloc[cal_i])
    hi = _pipeline("quantile", 0.90, seed).fit(X.iloc[fit_i], y[fit_i]).predict(X.iloc[cal_i])
    scores = np.maximum(lo - y[cal_i], y[cal_i] - hi)
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * level) / n)
    return float(max(np.quantile(scores, q), 0.0))


def train(df: pd.DataFrame, listing_type: str = "sale", test_months: int = 6, seed: int = 0) -> PriceModel:
    """Fit on everything except the last `test_months` months, test on those (time holdout),
    report 5-fold CV too, then refit on all rows for use."""
    d = df[(df["listing_type"] == listing_type) & df["listing_date"].notna()].copy()
    if len(d) < 200:
        raise ValueError(f"Need at least 200 {listing_type} listings with dates to train (got {len(d)}).")
    start = d["listing_date"].min().to_period("M").to_timestamp()
    cutoff = d["listing_date"].max().to_period("M").to_timestamp() - pd.DateOffset(months=test_months - 1)
    tr, te = d[d["listing_date"] < cutoff], d[d["listing_date"] >= cutoff]
    if len(te) < 30 or len(tr) < 100:
        raise ValueError("Not enough rows on one side of the time split.")
    X_tr, X_te = _frame(tr, start), _frame(te, start)
    # Trees cannot extrapolate a time trend into future months, so the trend is taken out
    # of the target first (estimated on the training period only) and added back after.
    trend = market_trend(tr, start)
    X_tr_nt, X_te_nt = X_tr.assign(months_since_start=0.0), X_te.assign(months_since_start=0.0)
    y_tr = np.log(tr["price_egp"].to_numpy()) - trend * X_tr["months_since_start"].to_numpy()
    point = _pipeline(seed=seed).fit(X_tr_nt, y_tr)
    margin = conformal_margin(X_tr_nt, y_tr, tr["listing_date"], seed)
    low = _pipeline("quantile", 0.10, seed).fit(X_tr_nt, y_tr)
    high = _pipeline("quantile", 0.90, seed).fit(X_tr_nt, y_tr)
    shift = trend * X_te["months_since_start"].to_numpy()
    pred = np.exp(point.predict(X_te_nt) + shift)
    lo, hi = np.exp(low.predict(X_te_nt) + shift - margin), np.exp(high.predict(X_te_nt) + shift + margin)
    # baseline: median price per m² of the area in the training period × size
    area_ppm2 = tr.groupby("area")["price_per_m2"].median()
    base = te["area"].map(area_ppm2).fillna(tr["price_per_m2"].median()) * te["area_m2"]
    metrics = {
        "rows_train": int(len(tr)), "rows_test": int(len(te)),
        "test_period": f"{cutoff:%Y-%m} to {d['listing_date'].max():%Y-%m}",
        "model": _metrics(te["price_egp"], pred),
        "baseline_area_median_ppm2": _metrics(te["price_egp"], base),
        "interval_80_coverage": float(((te["price_egp"] >= lo) & (te["price_egp"] <= hi)).mean()),
        "monthly_trend_pct": float(np.expm1(trend)),
        "interval_margin_log": margin,
    }
    cv = []
    for a, b in KFold(5, shuffle=True, random_state=seed).split(d):
        da, db = d.iloc[a], d.iloc[b]
        tr_k = market_trend(da, start)
        xa, xb = _frame(da, start), _frame(db, start)
        m = _pipeline(seed=seed).fit(xa.assign(months_since_start=0.0), np.log(da["price_egp"]) - tr_k * xa["months_since_start"])
        pb = np.exp(m.predict(xb.assign(months_since_start=0.0)) + tr_k * xb["months_since_start"])
        cv.append(_metrics(db["price_egp"], pb)["median_ape"])
    metrics["cv5_median_ape_mean"] = float(np.mean(cv))
    imp = permutation_importance(point, X_te_nt, np.log(te["price_egp"]) - shift, n_repeats=5, random_state=seed)
    metrics["importance"] = dict(sorted(zip(FEATURES, imp.importances_mean.round(4).tolist(), strict=True),
                                        key=lambda kv: -kv[1]))
    metrics["importance"].pop("months_since_start", None)
    # refit on everything for predictions
    trend_all = market_trend(d, start)
    X_all = _frame(d, start)
    y_all = np.log(d["price_egp"].to_numpy()) - trend_all * X_all["months_since_start"].to_numpy()
    X_all = X_all.assign(months_since_start=0.0)
    margin_all = conformal_margin(X_all, y_all, d["listing_date"], seed)
    model = PriceModel(listing_type, start, trend_all, margin_all, _pipeline(seed=seed).fit(X_all, y_all),
                       _pipeline("quantile", 0.10, seed).fit(X_all, y_all),
                       _pipeline("quantile", 0.90, seed).fit(X_all, y_all), d, metrics)
    return model
