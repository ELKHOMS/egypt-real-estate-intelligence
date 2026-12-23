# EstateIQ: Egypt Real Estate Intelligence

![tests](https://github.com/ELKHOMS/egypt-real-estate-intelligence/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

A data platform for Egyptian property listings: import a listings file, clean it, and get price per m² by area and
property type, side-by-side area comparisons with a significance test, rental yields, monthly trends, a map, a price
estimator with a calibrated range and comparable listings, and downloadable Excel and HTML reports.

> ⚠️ **No real market prices ship with this repository.** The demo file is **synthetic**: prices come from a made-up
> formula and are labelled as such everywhere (data file, database, dashboard banner, API field
> `synthetic_data`, reports). The ranking of areas in the screenshots is random and says nothing about the real
> market. To analyse the real market, import a dataset you have the right to use: your own data, an open-licence
> dataset, or a file a provider gave you. Every import records its source and licence.

**Live demo:** https://elkhoms-egypt-real-estate.streamlit.app

![Overview](docs/screenshots/01_overview.png)

## Features

| Area | What it does |
|---|---|
| Dataset management | Import CSV/Excel through the dashboard, CLI or code; source and licence stored per dataset; datasets can be combined or switched in the sidebar |
| Column mapping | Recognises common export names (`Price`, `Type`, `Size`, `District`, ...), handles "Area" meaning either district or size, Arabic and English values (`بيع`, `إيجار`, "Super Lux"), prices with commas and "EGP" |
| Cleaning | Rejects rows with missing fields, impossible sizes, duplicates and price-per-m² outliers (3 × IQR on the log scale within the same area and type); rejected rows are counted with their reason |
| Price analysis | Median, 25th and 75th percentile price per m² by area, by area and type, by property type |
| Area comparison | Two areas side by side with a Mann-Whitney U test and "chance a random listing in A costs more per m² than one in B" |
| Rent vs sale | Gross rental yield and price-to-rent years per area |
| Trends | Monthly median price per m² (3-month rolling) and last-12-months vs prior-12-months change |
| Map | Bubble map of areas (size = listings, colour = price per m²) on OpenStreetMap tiles |
| Price prediction | Gradient boosting on log price with a market-trend term, 80% range from conformalized quantile regression, 5 comparable listings |
| Reports | Excel workbook (6 sheets) and a self-contained HTML market report, both marked when the data is synthetic |
| Interfaces | Streamlit dashboard (10 tabs), FastAPI (`/areas`, `/compare`, `/rental-yield`, `/predict`, `/datasets`), CLI |

## Price model: how it is checked

Trained separately for sale and rent. Evaluated on the **last 6 months** of listings after training on the
months before (a time holdout, like using the model for new listings), plus 5-fold cross-validation.

Results on the synthetic demo data (they show that the evaluation works, not how well it would do on the market):

| Test: Jul-Dec 2025 | Sale (691 listings) | Rent (307 listings) |
|---|---|---|
| Median error, model | 13.7% | 21.4% |
| Median error, baseline (area median price/m² × size) | 32.6% | 33.8% |
| 80% range contains the real price | 79.7% | 77.5% |
| 5-fold CV median error | 13.4% | 19.9% |

Two details that matter:
- **Trend.** Trees cannot extrapolate a rising market into future months. The monthly growth of log price per m²
  is estimated within each area and type on the training period (it recovers the generator's +2.2% per month),
  taken out of the target and added back when predicting.
- **Calibrated range.** Raw 10%/90% quantile models covered only about 60% of test prices. The range is widened
  by conformal calibration on the latest 20% of the training period, which brought coverage to about 80%.

## Screenshots

| Compare areas | Rent vs sale |
|---|---|
| ![](docs/screenshots/03_compare_areas.png) | ![](docs/screenshots/04_rent_vs_sale.png) |
| **Trends** | **Price estimator** |
| ![](docs/screenshots/05_trends.png) | ![](docs/screenshots/06_price_estimator.png) |
| **Model evaluation** | **Data & sources** |
| ![](docs/screenshots/07_model_evaluation.png) | ![](docs/screenshots/08_data_sources.png) |

Screenshots of the running app (headless Chrome). The Map tab is not pictured: its OpenStreetMap tiles load from the
internet, which the build machine cannot reach.

## Installation

```bash
git clone https://github.com/ELKHOMS/egypt-real-estate-intelligence.git
cd egypt-real-estate-intelligence
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Python 3.11+. No secrets needed. Database: SQLite by default, any SQLAlchemy URL via `ESTATEIQ_DB`.

## Usage

```bash
python -m estateiq demo                         # load the synthetic demo data
python -m estateiq import listings.csv --name "My listings" \
       --source "exported from our CRM, Dec 2025" --licence "own data"
python -m estateiq train --listing-type sale    # evaluation report as JSON
python -m estateiq report --out reports/        # market_report.xlsx + market_report.html

streamlit run app.py
uvicorn estateiq.api:app --reload               # docs at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"listing_type": "sale",
  "property_type": "apartment", "area": "Maadi", "area_m2": 150, "bedrooms": 3, "bathrooms": 2,
  "finishing": "fully finished", "compound": true}'
```

The response includes `"synthetic_data": true` while the demo data is loaded.

### Using your own data

Minimum columns: listing type (sale/rent, or pass `--listing-type`), property type, area/district, size in m², price
in EGP. Optional: bedrooms, bathrooms, finishing, compound, listing date, latitude, longitude, id. Missing coordinates
are filled from the area table. The dashboard's Data tab lets you map columns by hand.

## Testing

```bash
pytest -q        # 20 tests, about 40 seconds (they train small models)
ruff check .
```

Covered: column mapping (including the ambiguous "Area"), Arabic/English value normalisation, cleaning of the planted
problems, geography fill, medians against pandas, filters, the Mann-Whitney comparison on known distributions, the
rental-yield formula, trend recovery, model vs baseline, interval coverage, monotonicity in size, comparables, reports,
dataset provenance and re-import, the API (including validation errors) and the CLI.

## Data sources

| Data | Source | Licence |
|---|---|---|
| `data/sample/listings_synthetic.csv` | generated by `estateiq/synthetic.py` | MIT, part of this project; **not real prices** |
| `data/geo/egypt_areas.csv` | 25 area centres entered by hand from public maps, approximate | MIT, part of this project |
| Your imports | whatever you load | recorded per dataset in the `datasets` table |

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
estateiq/
  ingest.py      column mapping, normalisation, validation, cleaning
  db.py          datasets (with provenance) and listings tables
  service.py     import pipeline, demo loading, model cache
  analysis.py    price per m², comparisons, yields, trends
  model.py       price model, trend term, conformal range, comparables
  reports.py     Excel and HTML reports
  synthetic.py   synthetic demo generator
  api.py, cli.py
app.py           Streamlit dashboard
```

## Technology stack

Python · pandas · scikit-learn (HistGradientBoosting, quantile loss) · SciPy · SQLAlchemy 2 · FastAPI · Streamlit ·
Plotly (map, charts) · openpyxl · pytest · ruff · GitHub Actions

## Limitations

- Listing prices are asking prices, not sale prices, and listings can stay online after they sell.
- The model knows only the columns in the file. View, floor, age, payment plan and exact location all move prices.
- Area centres are approximate; the model uses them only as rough location features.

## Roadmap

- Payment-plan handling (down payment, years) for off-plan units
- Exact coordinates and distance to landmarks when the data has them
- Hedonic price index per area
- Saved searches and price alerts

## Author

Anas Elkhamisy · [GitHub @ELKHOMS](https://github.com/ELKHOMS)
