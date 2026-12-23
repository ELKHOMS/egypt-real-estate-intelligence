"""Downloadable reports: Excel workbook and a self-contained HTML market report."""

from __future__ import annotations

import html
import io
from datetime import date

import pandas as pd

from . import analysis


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col[:200] if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(9, width + 2), 40)
    return buf.getvalue()


def market_sheets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "Sale by area": analysis.area_summary(df, listing_type="sale").round(1),
        "Rent by area": analysis.area_summary(df, listing_type="rent").round(1),
        "Sale by area & type": analysis.area_summary(df, ("area", "property_type"), "sale").round(1),
        "Rental yield": analysis.rent_vs_sale(df).round(4),
        "Year on year": analysis.yoy_change(df).round(4),
        "Listings": df.drop(columns=["dataset_id"], errors="ignore"),
    }


def html_report(df: pd.DataFrame, title: str = "Egypt real estate market report", synthetic: bool = True) -> str:
    def table(frame: pd.DataFrame, n=15) -> str:
        return frame.head(n).to_html(index=False, float_format=lambda x: f"{x:,.2f}", border=0, classes="t")

    sale = analysis.area_summary(df, listing_type="sale")[["area", "listings", "median_ppm2", "p25_ppm2", "p75_ppm2", "median_price"]]
    yld = analysis.rent_vs_sale(df)[["area", "sale_ppm2", "monthly_rent_ppm2", "gross_yield", "price_to_rent_years"]]
    yoy = analysis.yoy_change(df)[["area", "median_prior12m", "median_last12m", "change_pct"]]
    warn = ("<p class='warn'><b>Synthetic data.</b> Figures come from generated sample listings, not from the market. "
            "They show how the report works and must not be used as prices.</p>") if synthetic else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,Arial,sans-serif;max-width:960px;margin:2rem auto;color:#222}}
.t{{border-collapse:collapse;width:100%;font-size:14px}}.t td,.t th{{padding:4px 8px;border-bottom:1px solid #ddd;text-align:right}}
.t th:first-child,.t td:first-child{{text-align:left}}.warn{{background:#fff3cd;padding:8px 12px;border-radius:6px}}</style></head><body>
<h1>{html.escape(title)}</h1><p>Generated {date.today():%d %b %Y} · {len(df):,} listings · {df['area'].nunique()} areas</p>{warn}
<h2>Sale price per m² by area (EGP)</h2>{table(sale)}
<h2>Gross rental yield by area</h2><p>Annual asking rent per m² ÷ asking sale price per m²; before costs and vacancy.</p>{table(yld)}
<h2>Change in median sale price per m², last 12 months vs the 12 before</h2>{table(yoy)}
<p style="font-size:12px;color:#666">Medians of asking prices in listings; listings are not transactions.</p></body></html>"""
