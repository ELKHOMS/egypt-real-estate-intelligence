# Architecture

```mermaid
flowchart LR
    F[CSV / Excel] --> M[ingest.suggest_mapping<br/>+ manual mapping]
    M --> S[standardise<br/>types, Arabic/English values]
    S --> G[attach_geography<br/>area table]
    G --> C[clean<br/>rules + outliers]
    C -->|rejected + reason| R[(import summary)]
    C --> DB[(datasets + listings)]
    DB --> A[analysis.py]
    DB --> MO[model.py]
    A --> UI[Streamlit]
    MO --> UI
    A --> API[FastAPI]
    MO --> API
    A --> REP[reports.py<br/>Excel + HTML]
```

## Tables

| Table | Columns |
|---|---|
| `datasets` | name, source, licence, is_synthetic, rows_loaded, rows_rejected, imported_at |
| `listings` | dataset_id → datasets, listing_id, listing_type, property_type, area, city, governorate, area_m2, bedrooms, bathrooms, finishing, compound, listing_date, price_egp, price_per_m2, lat, lon, is_synthetic |

Importing a dataset with an existing name replaces it, so re-running an import does not duplicate rows.

## Cleaning rules (in order; the first failing rule is the recorded reason)

1. Required value missing (listing type, property type, area, size, price)
2. Unknown listing type
3. Size outside 15-5,000 m²
4. Price not positive
5. Bedrooms outside 0-15
6. Duplicate (same type, area, size, bedrooms, price and date)
7. Price per m² outside 3 × IQR of log(price per m²) within the same area, listing type and property type
   (only when the group has at least 8 listings)

## Price model

- Features: area, property type, finishing (categorical, native support in HistGradientBoosting), size, bedrooms,
  bathrooms, compound, latitude, longitude.
- Target: `log(price) − trend × months_since_start`. The trend is the within-(area, type) slope of log price per m² on
  time, fitted on the training rows only.
- Point model: squared error on the log target. Range: 10% and 90% quantile models, widened by a conformal margin
  computed on the latest 20% of training rows (split by date).
- Evaluation: time holdout (last 6 months) and 5-fold CV; baseline = area median price per m² × size.
- Comparables: same area and property type, ranked by |log size ratio| × 3 + bedroom difference × 0.3 + finishing mismatch × 0.3.
